import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tps import *
import numpy as np
from numpy import random as rnd
#from Process import ProcessStep
#from infrastructure.lndb import process
from direct.showbase.ShowBase import TextNode, NodePath, ShowBase, DirectObject
from direct.showbase.ShowBase import GeomVertexArrayFormat, GeomPoints, GeomLinestrips, Geom, GeomNode, GeomVertexFormat, GeomVertexData, GeomVertexWriter, GeomTriangles,DirectionalLight, PointLight, GeomVertexArrayData, GeomLines
from panda3d.core import TransparencyAttrib
#from skimage.measure import marching_cubes_lewiner
from skimage.measure import marching_cubes
from skimage.segmentation import flood_fill, watershed
import matplotlib.pyplot as plt 
import threading
from panda3d.core import Thread as pandaThread
from collections import defaultdict

from scipy import ndimage as ndi
from scipy.interpolate import *


import datetime, time
from panda3d.core import Filename
from panda3d.core import FontPool
from panda3d.core import StringStream
from panda3d.core import SamplerState, TextFont, DynamicTextFont

from direct.showbase.ShowBase import ShowBase

from direct.gui.DirectGui import *
from direct.gui.OnscreenText import OnscreenText

class Renderer():

    def __init__(self) -> None:
        self.font = self._loadLabelFont()


        pass

    @staticmethod
    def _loadLabelFont():
        """Robustly locate and load a TrueType font for 3D text labels.

        Historical bug: this used ``loader.loadFont("calibri.ttf")`` which
        relies on Panda3D's model-path resolution. In a conda env (and on any
        non-Windows machine) ``calibri.ttf`` is not on the model path, so
        ``loadFont`` returned ``None`` and every ``TextNode.setFont(None)``
        call left labels invisible. Here we search a list of candidate
        absolute paths, wrap the first hit in ``Filename.fromOsSpecific`` so
        Panda3D opens it directly, and fall back to Panda3D's built-in
        default font if nothing is found — so labels always render.
        """
        module_dir = os.path.dirname(os.path.abspath(__file__))

        # Preferred font names, in order.
        preferred_names = [
            #"calibri.ttf", "Calibri.ttf",
            "arial.ttf",   "Arial.ttf",
            "DejaVuSans.ttf",
            "LiberationSans-Regular.ttf",
            "FreeSans.ttf",
        ]

        # Directories to search. All entries are pushed through
        # os.path.normpath() below so forward/backslash mismatches can't bite
        # us later when we hand the resolved path to Panda3D.
        search_dirs = [
            module_dir,                                # bundled with repo
            os.path.join(module_dir, "fonts"),
            r"C:\Windows\Fonts",                       # native Windows
            "/mnt/c/Windows/Fonts",                    # WSL
            "/usr/share/fonts/truetype/dejavu",        # Debian/Ubuntu
            "/usr/share/fonts/truetype/liberation",
            "/usr/share/fonts/truetype/freefont",
            "/usr/share/fonts/TTF",                    # Arch
            "/Library/Fonts",                          # macOS
            "/System/Library/Fonts",
        ]
        # Also look inside the active conda env, if any.
        conda_prefix = os.environ.get("CONDA_PREFIX")
        if conda_prefix:
            search_dirs.extend([
                os.path.join(conda_prefix, "fonts"),
                os.path.join(conda_prefix, "share", "fonts"),
                os.path.join(conda_prefix, "Library", "fonts"),
            ])

        resolved = None
        for d in search_dirs:
            if not d or not os.path.isdir(d):
                continue
            for name in preferred_names:
                candidate = os.path.join(d, name)
                if os.path.isfile(candidate):
                    resolved = candidate
                    break
            if resolved:
                break

        if resolved is not None:
            # Panda3D's loader.loadFont wants a *string* path in Panda's
            # internal Unix-style form (e.g. "/c/Windows/Fonts/arial.ttf").
            # Gotchas we hit along the way:
            #   1) loader.loadFont rejects a Filename *object* on newer
            #      Panda3D with "bad argument type for built-in operation" —
            #      we have to pass its string form via getFullpath().
            #   2) Filename.fromOsSpecific only rewrites the "C:" drive-letter
            #      prefix to "/c" when the input uses *native* OS separators.
            #      If we hand it "C:/Windows/Fonts/arial.ttf" with forward
            #      slashes, the drive letter leaks through as "c:/..." and
            #      Panda logs:
            #        :express(warning): Filename uses Windows-style path: ...
            #        :express(warning):   expected Unix-style path: ...
            #        :pnmtext(error): Unable to find font file ...
            #      Calling os.path.normpath() first forces backslashes on
            #      Windows so fromOsSpecific can do its job.
            native_resolved = os.path.normpath(resolved)
            panda_path = Filename.fromOsSpecific(native_resolved).getFullpath()

            font = loader.loadFont(panda_path)
            #font = loader.loadFont('/E/Workshop/Submission2026/arial.egg')
            #font = loader.loadFont('arial.egg')
            if font is not None and font.isValid():
                # Polygon mode = glyphs become real tessellated triangles
                # from the TTF outline. Immune to the atlas-page issue that
                # made letters collapse into single line/point artifacts
                # when scaled large in 3D.
                Renderer._configureFontQuality(font, use_polygon_mode=True)
                print(f"[Display3D] Loaded label font: {resolved}")
                print(f"[Display3D]   (Panda3D path: {panda_path})")
                return font
            print(f"[Display3D] WARNING: Panda3D failed to load "
                  f"'{resolved}' (panda_path='{panda_path}'); "
                  f"falling back to default font.")
        else:
            print("[Display3D] WARNING: no label font found in search paths; "
                  "falling back to Panda3D default font. Text labels will "
                  "still render but won't match the intended typeface.")

        # Last-resort fallback: Panda3D's built-in static font. Always valid,
        # guarantees labels are visible even if every TTF lookup failed.
        default = TextNode.getDefaultFont()
        return default

    @staticmethod
    def _configureFontQuality(font,
                              pixels_per_unit=80,
                              page_size=(1024, 1024),
                              use_polygon_mode=False):
        """Make DynamicTextFont labels stay crisp when scaled in 3D.

        Background: ``loader.loadFont`` returns a ``DynamicTextFont`` by
        default, which rasterizes glyphs into a texture atlas at only
        ~40 pixels per unit on a small page. Labels in this Renderer are
        scaled ``10,10,10`` in 3D, so that low-res atlas gets magnified an
        order of magnitude and the edges smear into "smudged lines." Fix:

          * raise pixels-per-unit so each glyph is baked at higher resolution
          * raise the atlas page size to fit the bigger glyphs
          * enable linear/mipmap filtering so remaining magnification is soft
            rather than blocky
          * optionally switch to RM_polygon, which tessellates glyph outlines
            into real geometry — perfectly crisp at any scale, at the cost of
            more triangles per label.
        """
        if font is None:
            return

        # Only DynamicTextFont has these knobs. The static fallback font
        # doesn't — and that's fine, it's already a pre-baked bitmap.
        if not isinstance(font, DynamicTextFont):
            return

        try:
            font.setPixelsPerUnit(pixels_per_unit)
        except Exception as e:
            print(f"[Display3D] setPixelsPerUnit failed: {e}")

        try:
            font.setPageSize(*page_size)
        except Exception as e:
            print(f"[Display3D] setPageSize failed: {e}")

        # Softer glyph scaling; the default nearest filter looks jagged.
        try:
            font.setMinfilter(SamplerState.FT_linear_mipmap_linear)
            font.setMagfilter(SamplerState.FT_linear)
            font.setAnisotropicDegree(4)
        except Exception as e:
            print(f"[Display3D] font filter setup failed: {e}")

        # A small outline can also hide residual atlas blur; disabled by
        # default but cheap to re-enable if needed:
        # font.setOutline((0, 0, 0, 1), 0.8, 0.2)

        if use_polygon_mode:
            try:
                font.setRenderMode(TextFont.RM_polygon)
                #font.setRenderMode(TextFont.RMSolid)
                # Polygon mode ignores pixels-per-unit — glyphs become real
                # geometry, so they stay sharp no matter how they're scaled.
                print("[Display3D] Font render mode: RM_polygon "
                      "(vector outlines, crisp at any zoom)")
            except Exception as e:
                print(f"[Display3D] polygon render mode failed: {e}")
        else:
            print(f"[Display3D] Font quality: "
                  f"pixels_per_unit={pixels_per_unit}, "
                  f"page_size={page_size}, linear-mipmap filtering")

    def CreateVectorField(self, name, verts, normals):
        DataProcessor.describe('normals', normals)
        normals = normals * 15.0
        count = len(verts)
        newverts = np.zeros(shape = (count *2, 3))
        newverts[0::2] = verts[:]
        newverts[1::2] = verts[:] +  normals[:]

        newnormals= np.zeros(shape = (count *2, 3))
        newnormals[0::2] = normals[:]
        newnormals[1::2] = normals[:]

        colors = np.ones(shape = (count *2, 4))
        
        faces = np.arange(count * 2)
        return self.create3DObject(name, newverts, newnormals, colors, faces, facetype = 'lines')


    def CreatePointCloudFast(self, scan, threshold = 0.01, name='unnamed'):
        
        orgScan = scan.astype(int)
        DataProcessor.describe('orgScan', orgScan)

        scan = DataProcessor.normalize(scan.copy())
        condition = scan>=threshold
        verts2 = np.argwhere(condition)
        count = verts2.shape[0]
        #print("vertextCount " + str(count))
        verts = verts2.copy()
        #verts2, faces, normals, values = marching_cubes(scan, )

        uniqueVals = np.unique(orgScan)
        uniqueVals.sort()
        colCount = len (uniqueVals)

        #cols = np.random.uniform(size = (colCount, 4))
        cols = np.ones((colCount, 4))
        c = np.arange(1,colCount+1)
        c = c/colCount
        r,g,b =  np.random.uniform(low=0.3, high=8.0, size=(3,))
        cols[:, 0] = r
        cols[:, 1] = g
        cols[:, 2] = b
        cols[:, 3] = c

        colsD = {}
        
        for i in range(0, colCount):
            colsD[uniqueVals[i]] = cols[i]


        colors = np.ones((count, 4)) 
        for i in range(0, count):
            colors[i] = colsD[orgScan[verts[i][0], verts[i][1], verts[i][2]]]

        DataProcessor.describe('colors', colors)
        print(colsD)

        verts[:, 0] = verts2[:, 2]- scan.shape[2]/2
        verts[:, 1] = verts2[:, 1]- scan.shape[1]/2
        verts[:, 2] = verts2[:, 0]#- scan.shape[0]/2

        
        return self.createCubeForPoints(name, verts, colors)


    def createCubeForPoints(self, name, verts, colors , sz = 1):
        newcount = len(verts) * 8
        newvert = np.zeros(shape = (newcount, 3))
        newvert[0::8] = verts[:, :] + (0, 0, 0)
        newvert[1::8] = verts[:, :] + (0, 0, sz)
        newvert[2::8] = verts[:, :] + (0, sz, 0)
        newvert[3::8] = verts[:, :] + (0, sz, sz)
        newvert[4::8] = verts[:, :] + (sz, 0, 0)
        newvert[5::8] = verts[:, :] + (sz, 0, sz)
        newvert[6::8] = verts[:, :] + (sz, sz, 0)
        newvert[7::8] = verts[:, :] + (sz, sz, sz)

        newvert[:] = newvert[:] - (sz/2.0, sz/2.0, 0.0)

        
        newcolors = np.ones(shape = (newcount, 4))
        newcolors[0::8] = colors
        newcolors[1::8] = colors
        newcolors[2::8] = colors
        newcolors[3::8] = colors
        newcolors[4::8] = colors
        newcolors[5::8] = colors
        newcolors[6::8] = colors
        newcolors[7::8] = colors


        normals = np.zeros(shape = (newcount, 3))
        normals[0::8] = (0, 0, 0)
        normals[1::8] = (0, 0, 1)
        normals[2::8] = (0, 1, 0)
        normals[3::8] = (0, 1, 1)
        normals[4::8] = (1, 0, 0)
        normals[5::8] = (1, 0, 1)
        normals[6::8] = (1, 1, 0)
        normals[7::8] = (1, 1, 1)

        faces = np.zeros(shape = (len(verts) * 12, 3))
        arr = np.zeros(shape = (12, 3))
        arr[0] = (0, 1, 5)
        arr[1] = (5, 4, 0)

        arr[2] = (1, 3, 7)
        arr[3] = (7, 5, 1)

        arr[4] = (2, 3, 7)
        arr[5] = (7, 6, 2)

        arr[6] = (0, 2, 6)
        arr[7] = (6, 4, 0)

        arr[8] = (4, 6, 7)
        arr[9] = (7, 5, 4)

        arr[10] = (0, 2, 3)
        arr[11] = (3, 1, 0)

        for i in range(0, len(verts)):
            for j in range(0, 12):
                faces[i * 12 + j] = arr[j] + (i*8, i*8, i*8)

        return self.create3DObject(name, newvert, normals, newcolors, faces, facetype = 'triangles')

    def CreateObjectFromNpDict(self, npDict, name='unnamed'):
        #verts, faces, normals, values = marching_cubes_lewiner(scan)

        createdObjs = []
        createdNames = []
        createdKeys = []

        for key in npDict.item().keys():

            obj = npDict.item().get(key)
            verts = obj['verts']
            normals = obj['normals']
            colors = obj['colors']
            faces = obj['faces']

            createdName = name +'_' + str(key)
            createdObj = self.create3DObject(createdName, verts, normals, colors, faces, facetype = 'triangles')

            createdNames.append(createdName)
            createdObjs.append(createdObj)
            createdKeys.append(key)

        return createdNames, createdObjs, createdKeys



    def CreateNiiGzMCLSurfaceFast(self, niigz, mask = None, name='unnamed'):
        #verts, faces, normals, values = marching_cubes_lewiner(scan)
        condition = niigz.get_fdata().astype(np.int32)

        print(np.unique(condition))
        mask = condition == 3
        
        condition = condition * mask
        print(np.unique(condition))

        condition = condition.astype(np.float32)


        
        
        #if(condition.dtype != bool):
        #    #condition = DataProcessor.normalize(condition.copy())
        #    condition = DataProcessor.normalize(condition.copy())
        #    #condition = condition>=0.01

        

        #lewiner
        try:
            verts2, faces, normals, values = marching_cubes(condition, method = 'lewiner')#, mask = mask)
        except Exception as E:
            print(E)
            return None

        #lorensen
        #verts2, faces, normals, values = marching_cubes(condition, method = 'lorensen', mask = mask)

        count = len(verts2)

        #verts = verts2.copy()

        verts3 = np.ones(shape=(count, 4))
        verts3[:, 0:3] = verts2

        verts3 = verts3 @ niigz.affine

        verts2 = verts3[:, 0:3]


        '''
        shift = False
        if(shift):
            verts[:, 0] = verts2[:, 2]- scan.shape[2]/2
            verts[:, 1] = verts2[:, 1]- scan.shape[1]/2
            verts[:, 2] = verts2[:, 0]#- scan.shape[0]/2
        else:
            verts[:, 0] = verts2[:, 2]#- scan.shape[2]/2
            verts[:, 1] = verts2[:, 1]#- scan.shape[1]/2
            verts[:, 2] = verts2[:, 0]#- scan.shape[0]/2
        '''
        normals[:, 0] = normals[:,2]
        normals[:, 1] = normals[:,1]
        normals[:, 2] = normals[:,0]

        colors = np.ones((count, 4)) 
        colors[:, 0] = colors[:, 0] * values[:] * 224.0/255.0
        colors[:, 1] = colors[:, 1] * values[:] * 177.0/255.0
        colors[:, 2] = colors[:, 2] * values[:] * 132.0/255.0
        
        x,y,z = condition.shape[2], condition.shape[1], condition.shape[0]
        mxd = x*x+y*y+z*z
        for i in range(0, count):
            x,y,z = verts2[i, 0], verts2[i, 1], verts2[i, 2]
            d = 1.0-(x*x+y*y+z*z)/mxd
            colors[i, 3] = d    


        return self.create3DObject(name, verts2, normals, colors, faces, facetype = 'triangles')

    def CreateMCLSurfaceFast(self, scan, mask = None, name='unnamed'):
        
        #verts, faces, normals, values = marching_cubes_lewiner(scan)
        condition = scan
        if(scan.dtype != bool):
            scan = DataProcessor.normalize(scan.copy())
            condition = scan>=0.01

        #lewiner
        try:
            verts2, faces, normals, values = marching_cubes(condition, method = 'lewiner')#, mask = mask)
        except Exception as E:
            print(E)
            return None

        #lorensen
        #verts2, faces, normals, values = marching_cubes(condition, method = 'lorensen', mask = mask)

        count = len(verts2)

        verts = verts2.copy()
        shift = False
        if(shift):
            verts[:, 0] = verts2[:, 2]- scan.shape[2]/2
            verts[:, 1] = verts2[:, 1]- scan.shape[1]/2
            verts[:, 2] = verts2[:, 0]#- scan.shape[0]/2
        else:
            verts[:, 0] = verts2[:, 2]#- scan.shape[2]/2
            verts[:, 1] = verts2[:, 1]#- scan.shape[1]/2
            verts[:, 2] = verts2[:, 0]#- scan.shape[0]/2

        normals[:, 0] = normals[:,2]
        normals[:, 1] = normals[:,1]
        normals[:, 2] = normals[:,0]

        colors = np.ones((count, 4)) 
        colors[:, 0] = colors[:, 0] * values[:] * 224.0/255.0
        colors[:, 1] = colors[:, 1] * values[:] * 177.0/255.0
        colors[:, 2] = colors[:, 2] * values[:] * 132.0/255.0
        
        x,y,z = scan.shape[2], scan.shape[1], scan.shape[0]
        mxd = x*x+y*y+z*z
        for i in range(0, count):
            x,y,z = verts[i, 0], verts[i, 1], verts[i, 2]
            d = 1.0-(x*x+y*y+z*z)/mxd
            colors[i, 3] = d    


        return self.create3DObject(name, verts, normals, colors, faces, facetype = 'triangles')

    
    def CreateEmpty3DObject(self, name):
        array = GeomVertexArrayFormat()
        array.addColumn("vertex", 3, Geom.NTFloat32, Geom.CPoint)
        array.addColumn("normal", 3, Geom.NTFloat32, Geom.CPoint)
        array.addColumn("color", 4, Geom.NTFloat32, Geom.CPoint)
        #array.addColumn("texcoord", 2, Geom.NTFloat32, Geom.CTexcoord)
        
        format = GeomVertexFormat()
        format.addArray(array)
        format = GeomVertexFormat.registerFormat(format)
        
        vdata = GeomVertexData(name, format, Geom.UHDynamic)
        
        vdata.unclean_set_num_rows(0)

        lines = GeomLines(Geom.UHDynamic)            
        geom = Geom(vdata)
        geom.addPrimitive(lines)
        node = GeomNode(name)
        node.addGeom(geom)
        
        p3dObj = {}
        p3dObj['name'] = name
        p3dObj['node'] = node
        return p3dObj

    def AddLine(self, p1, p2, color, p3dObj):
        
        if(len(color)==3):
            color=[color[0], color[1], color[2], 1]

        newdata = np.zeros(20, dtype=np.single)
        newdata[0:3] = p1[2], p1[1], p1[0]
        newdata[3:6] = np.array([1,1,1])
        newdata[6:10] = color
        
        newdata[10:13] = p2[2], p2[1], p2[0]
        newdata[13:16] = np.array([1,1,1])
        newdata[16:20] = color
        
        geomNode = p3dObj['node']
        if(geomNode.getNumGeoms()>0):
            geom = geomNode.getGeom(0)
            vdata = GeomVertexData(geom.getVertexData())
            numberOfRows = vdata.getNumRows()
            lines = geom.getPrimitive(0)

        vdata.setNumRows(numberOfRows + 2)
        # copy data
        varray = vdata.modify_array(0)
        view = memoryview(varray).cast('B').cast('f')
        
        view[10*numberOfRows:] = newdata.data

        lines = GeomLines(lines)#Geom.UHDynamic)            
        
        # add primitive indecies
        lines.addVertices(numberOfRows, numberOfRows+1)
        
        geom = Geom(vdata)
        geom.addPrimitive(lines)
        geomNode.set_geom(0, geom)
        
        return
    
    def makeVertexData(self, name):
        array = GeomVertexArrayFormat()
        array.addColumn("vertex", 3, Geom.NTFloat32, Geom.CPoint)
        array.addColumn("normal", 3, Geom.NTFloat32, Geom.CPoint)
        array.addColumn("color", 4, Geom.NTFloat32, Geom.CPoint)
        #array.addColumn("texcoord", 2, Geom.NTFloat32, Geom.CTexcoord)
        
        format = GeomVertexFormat()
        format.addArray(array)
        format = GeomVertexFormat.registerFormat(format)
        
        vdata = GeomVertexData(name, format, Geom.UHDynamic)
        
        vdata.unclean_set_num_rows(0)

        return vdata
    
    def ReshapeFrameCoords(self, arr):
        x = arr[0].flatten()
        y = arr[1].flatten()
        z = arr[2].flatten()

        result = np.stack((x,y,z), axis=-1)
        return result



    def InterpolatedValues(self, candidate, nominal, actual):
        result = candidate.copy()

        print('candidate ' + str(candidate.shape))
        print('nominal ' + str(nominal.shape))
        print('actual ' + str(actual.shape))
        

        nominal = self.ReshapeFrameCoords(nominal)
        actual = self.ReshapeFrameCoords(actual)
        print('nominal ' + str(nominal.shape))
        print('actual ' + str(actual.shape))

        
        result = RBFInterpolator(nominal, actual)(candidate)
        #result = LinearNDInterpolator(nominal, actual)(candidate)
        
        
        print('result ' + str(result.shape))
        
        return result
    
    def ModifyCommand(self, unpackedParams, p3dObj):
        name = p3dObj['name']
        geomNode = p3dObj['node']
        nodePath = p3dObj['nodePath']
        nodePath.setRenderModeThickness(2)
        #if(geomNode.getNumGeoms()>0):
        #    geom = geomNode.getGeom(0)

        

        color = (1,1,1,1)
        if('color' in unpackedParams.keys()):
            color = unpackedParams['color']

        geoms = defaultdict(lambda:None)

        for k in unpackedParams.keys():
            if('tps' in k):
                print('tps called')
                ldata = unpackedParams[k]
                nominal = ldata[0]
                actual = ldata[1]
                #rows = ldata.shape[0]
                #d = ldata[0:4]
                #c = ldata[4:]


                for i in range(0, geomNode.getNumGeoms()):
                    geom = geomNode.modifyGeom(i)
                    #vdata = geom.getVertexData()
                    vdata = geom.modifyVertexData()

                    numberOfRows = vdata.getNumRows()
                    if(numberOfRows==0):
                        continue

                    procData = np.ones((numberOfRows, 3), dtype=np.single)


                    varray = vdata.modify_array(0)
                    #varray = vdata.getArray(0)
                    view = memoryview(varray).cast('B').cast('f')
                    view2=np.asarray(view).copy()
                    view2 = view2.reshape(-1, 10)
                    #procData[:, 0:3] = view2[:, 0:3]
                    procData[:, 0] = view2[:,2]
                    procData[:, 1] = view2[:,1]
                    procData[:, 2] = view2[:,0]
                    
                    print('procData len ' + str(len(procData)))
                    #print('c len ' + str(len(c)))
                    #if(len(procData) > len(c)):
                    #    procData = procData[:len(c)]

                    #procData = ctps_wrap_pts(procData, c, d.T)
                    procData = self.InterpolatedValues(procData, nominal, actual)

                    #view [:] = procData.astype(np.single).flatten().data

                    view2[:,0] = procData[:, 2]
                    view2[:,1] = procData[:, 1]
                    view2[:,2] = procData[:, 0]
                    
                    ### TODO copy back data

                    #view[10*numberOfRows:] = newdata.flatten().data

                    vdata = self.makeVertexData(name)

                    vdata.setNumRows(numberOfRows)
                
                    # copy data
                    varray = vdata.modify_array(0)
                    view = memoryview(varray).cast('B').cast('f')
                    view[:] = view2.flatten().data

                    geom.setVertexData(vdata)

                #print('d : ' + str(d))        
                #print('c: ' + str(c))        

        return 
    
    def AddCommand(self, unpackedParams, p3dObj):
        name = p3dObj['name']
        geomNode = p3dObj['node']
        nodePath = p3dObj['nodePath']
        nodePath.setRenderModeThickness(2)
        #if(geomNode.getNumGeoms()>0):
        #    geom = geomNode.getGeom(0)

        vdata = self.makeVertexData(name)

        color = (1,1,1,1)
        if('color' in unpackedParams.keys()):
            color = unpackedParams['color']

        geoms = defaultdict(lambda:None)

        for k in unpackedParams.keys():
            if('text' in k):
                ldata = unpackedParams[k]
                #print(ldata)

                for textData in ldata:

                    text = TextNode(str(textData[0]))
                    _font = self.font if self.font is not None else TextNode.getDefaultFont()
                    text.setFont(_font)

                    text.setText(str(textData[0]))
                    text.setTextColor(*color)
                    # Bake the TextNode into a static GeomNode *before*
                    # wrapping in a NodePath. Wrapping the TextNode itself
                    # (NodePath(text)) creates a lazy/dynamic node whose
                    # regeneration can race with font-atlas construction and
                    # produce collapsed-to-a-line glyphs under large scales.
                    # text.generate() snapshots the glyph geometry right now
                    # and returns a plain PandaNode that is safe to scale.
                    text_geom = text.generate()
                    text3d = NodePath(text_geom)
                    text3d.setScale(10, 10, 10)
                    text3d.setPos(textData[3], textData[2], textData[1])
                    text3d.setTwoSided(True)

                    text3d.reparentTo(nodePath)

                pass

            if('lines' in k):
                ldata = unpackedParams[k]
                ldata = ldata.reshape(ldata.shape[0] * 2, ldata.shape[2])

                newdata = np.zeros((ldata.shape[0], 10), dtype=np.single)
                newdata[:, 0] = ldata[:,2]
                newdata[:, 1] = ldata[:,1]
                newdata[:, 2] = ldata[:,0]

                newdata[:, 3:6] = np.ones((ldata.shape[0], 3), dtype=np.single)
                newdata[:, 6:10] = np.ones((ldata.shape[0], 4), dtype=np.single) * color
                
                numberOfRows = vdata.getNumRows()
                vdata.setNumRows(numberOfRows + ldata.shape[0])
                
                # copy data
                varray = vdata.modify_array(0)
                view = memoryview(varray).cast('B').cast('f')
                view[10*numberOfRows:] = newdata.flatten().data

                #lines = geom.getPrimitive(0)
                lines = GeomLines(Geom.UHDynamic)            
                
                # add primitive indecies

                for i in range(0, ldata.shape[0], 2):
                    lines.addVertices(numberOfRows + i , numberOfRows +i+1 )

                lines.closePrimitive()

                if(geoms['lines'] == None):
                    geoms['lines'] = Geom(vdata)
                geoms['lines'].addPrimitive(lines)

            if('points' in k):
                ldata = unpackedParams[k]
                numOfNewRows = ldata.shape[0]

                newdata = np.zeros((numOfNewRows, 10), dtype=np.single)
                newdata[:, 0] = ldata[:,2]
                newdata[:, 1] = ldata[:,1]
                newdata[:, 2] = ldata[:,0]

                newdata[:, 3:6] = np.ones((numOfNewRows, 3), dtype=np.single)
                newdata[:, 6:10] = np.ones((numOfNewRows, 4), dtype=np.single) * color
                
                numberOfRows = vdata.getNumRows()
                vdata.setNumRows(numberOfRows + numOfNewRows)
                
                # copy data
                varray = vdata.modify_array(0)
                view = memoryview(varray).cast('B').cast('f')
                view[10*numberOfRows:] = newdata.flatten().data

                #lines = geom.getPrimitive(0)
                points = GeomPoints(Geom.UHDynamic)
                points.addConsecutiveVertices(numberOfRows, numOfNewRows)
                points.closePrimitive()
                if(geoms['points'] == None):
                    geoms['points'] = Geom(vdata)
                geoms['points'].addPrimitive(points)

            if('polygon' in k):
                ldata = unpackedParams[k]
                numOfNewRows = ldata.shape[0]

                newdata = np.zeros((numOfNewRows, 10), dtype=np.single)
                newdata[:, 0] = ldata[:,2]
                newdata[:, 1] = ldata[:,1]
                newdata[:, 2] = ldata[:,0]


                newdata[:, 3:6] = np.ones((numOfNewRows, 3), dtype=np.single)
                newdata[:, 6:10] = np.ones((numOfNewRows, 4), dtype=np.single) * color
                
                numberOfRows = vdata.getNumRows()
                vdata.setNumRows(numberOfRows + numOfNewRows)
                
                # copy data
                varray = vdata.modify_array(0)
                view = memoryview(varray).cast('B').cast('f')
                view[10*numberOfRows:] = newdata.flatten().data

                
                #lines = geom.getPrimitive(0)
                lineStrips = GeomLinestrips(Geom.UHDynamic)
                #lineStrips.addVertices(numberOfRows, numberOfRows+1)
                #lineStrips.addVertices(numberOfRows+2, numberOfRows+3)
                lineStrips.addConsecutiveVertices(numberOfRows, numOfNewRows)
                lineStrips.addVertex(numberOfRows)
                lineStrips.closePrimitive()
                #print(lineStrips.getNumVertices())
                #print(vdata)
                if(geoms['poly'] == None):
                    geoms['poly'] = Geom(vdata)
                geoms['poly'].addPrimitive(lineStrips)

        for k in geoms.keys():
            geomNode.addGeom(geoms[k])
        return


    def create3DObject(self, name, verts, normals, colors, faces, facetype = 'triangles'):
        count = len(verts)
        vertData = np.concatenate((verts, normals, colors), axis = 1, dtype=np.single)
        vertDataFlat = vertData.flatten()

        facesData = faces.astype(np.uint32)
        facesDataFlat = facesData.flatten().copy()

        array = GeomVertexArrayFormat()
        array.addColumn("vertex", 3, Geom.NTFloat32, Geom.CPoint)
        array.addColumn("normal", 3, Geom.NTFloat32, Geom.CPoint)
        array.addColumn("color", 4, Geom.NTFloat32, Geom.CPoint)
        #array.addColumn("texcoord", 2, Geom.NTFloat32, Geom.CTexcoord)
        
        format = GeomVertexFormat()
        format.addArray(array)
        format = GeomVertexFormat.registerFormat(format)
        
        vdata = GeomVertexData(name, format, Geom.UHStatic)
        vdata.unclean_set_num_rows(count)
        varray = vdata.modify_array(0)
        view = memoryview(varray).cast('B').cast('f')
        
        print('addingVert')
        view[:] = vertDataFlat.data

        #texcoord.addData2(1, 0)
        print('addingTriangles')
        
        sz = facesDataFlat.shape[0]

        triangles = GeomTriangles(Geom.UHDynamic)
        points = GeomPoints(Geom.UHDynamic)
        lines = GeomLines(Geom.UHDynamic)            


        if(facetype == 'triangles'):
            tris_prim = triangles
        if(facetype == 'points'):
            tris_prim = points
        if(facetype == 'lines'):
            tris_prim = lines
        tris_prim.setIndexType(Geom.NT_uint32)
        tris_array = tris_prim.modify_vertices(sz)
        tris_array.unclean_set_num_rows(sz)

        view2 = memoryview(tris_array).cast('B').cast('I')
        #vv = np.array(view2)
        #np.copyto(vv, df)
        view2[:] = facesDataFlat.view(dtype=np.dtype('I'))
        geom = Geom(vdata)
        geom.addPrimitive(tris_prim)
        node = GeomNode(name)
        node.addGeom(geom)

        #return name, node, geom, vdata, triangles, points, lines
        #return node, name
    
        p3dObj = {}
        p3dObj['name'] = name
        p3dObj['node'] = node

        #return name, node, geom, vdata, lines
        return p3dObj
    
    def CreateAxisFrame2(self, size, step=100):
        name = 'axis'
        p3dObj = self.CreateEmpty3DObject(name)
        node = p3dObj['node']
        color = (0.75, 0.75, 0.75, 0.5)
        self.AddLine((-size, 0,0), (+size, 0,0), color, p3dObj)
        self.AddLine((0, -size, 0), (0, +size, 0), color, p3dObj)
        self.AddLine((0, 0, -size), (0,0, +size), color, p3dObj)

        color = (0.8125, 0.8125, 0.8125, 0.25)
        for i in range(-size, size, step):
            self.AddLine((0, -size, i), (0, +size, i), color, p3dObj)
            self.AddLine((0, i, -size), (0, i, +size), color, p3dObj)

        return node, name

    def CreateAxisFrame(self, size):
        name = 'AxisFrame'
        array = GeomVertexArrayFormat()
        array.addColumn("vertex", 3, Geom.NTFloat32, Geom.CPoint)
        array.addColumn("color", 3, Geom.NTFloat32, Geom.CPoint)
        
        format = GeomVertexFormat()
        format.addArray(array)
        format = GeomVertexFormat.registerFormat(format)
        
        vdata = GeomVertexData(name, format, Geom.UHStatic)
        vdata.setNumRows(6)
        
        vertex = GeomVertexWriter(vdata, 'vertex')
        
        color = GeomVertexWriter(vdata, 'color')

        vertex.addData3(-size, 0, 0)
        color.addData4((1,0,0,1))

        vertex.addData3(size, 0, 0)
        color.addData4((1,0,0,1))

        vertex.addData3(0, -size, 0)
        color.addData4((0,1,0,1))

        vertex.addData3(0, size, 0)
        color.addData4((0,1,0,1))

        vertex.addData3(0, 0, -size)
        color.addData4((0,0,1,1))

        vertex.addData3(0, 0, size)
        color.addData4((0,0,1,1))

        prim = GeomLines(Geom.UHStatic)
        prim.add_vertices(0, 1)
        prim.add_vertices(2, 3)
        prim.add_vertices(4, 5)
        
                            
        geom = Geom(vdata)
        geom.addPrimitive(prim)
        
        node = GeomNode(name)
        node.addGeom(geom)
        

        p3dObj = {}
        p3dObj['name'] = name
        p3dObj['node'] = node

        #return name, node, geom, vdata, lines
        return p3dObj
        #return node, name
    

class DataProcessor:
    def describe(name, arr):
        print(name)
        print(type(arr))
        print(arr.shape)
        DataProcessor.printMinMax(name, arr)

    
    def printMinMax(name, arr):
        minv = np.min(arr)
        maxv = np.max(arr)
        
        print(str(name) + "- type: " + str(arr.dtype) + " minMax: " + str(minv) + ", " + str(maxv))
    
    def normalize(arr):
        minv = np.min(arr)
        maxv = np.max(arr)

        result = (arr - minv) / (maxv-minv)

        minv = np.min(result)
        maxv = np.max(result)
        
        return result


class ColorPallet():
    
    def __init__(self, arr):
        minDist = np.min(arr)
        maxDist = np.max(arr)
        
        rnd.seed(19820119)
        self.minDist = minDist
        self.maxDist = maxDist
        
        self.counts = defaultdict(int)
        
        minv = self.getIndex(minDist)
        maxv = self.getIndex(maxDist)+1
        print("colorIndex (min, max): "+str((minv, maxv)))
        
        self.colors = []
        for i in range(self.getIndex(minDist), self.getIndex(maxDist)+1):
            #color = (rnd.random(), rnd.random(), rnd.random())
            k = float(i - minv) / float(maxv - minv)
            color = (k, 0.5, 1-k) 
            print(color)
            self.colors.append(color)

    def getIndex(self, value):
        index = int(round(value - self.minDist))
        self.counts[index] = self.counts[index]+1 
        return index
    
    def getColor(self, value):
        return self.colors[self.getIndex(value)]
        
    def printCounts(self):
        
        keys = list(self.counts.keys())
        keys.sort()       
        
        
        for k in keys:
            print(str(k) + ": " + str(self.counts[k]) + ": " + str(self.colors[k]))
