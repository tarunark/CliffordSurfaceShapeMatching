'''
Created on 29 Jan 2020

@author: tarunark

'''
import threading
import sys
import os
import time
from collections import defaultdict

import PyQt5 as qt5
from PyQt5 import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *
import PyQt5.QtCore as qt

import numpy as np
from random import random
from DisplayWindowGUI import Panda3DDisplayWindow, Renderer
from rpc import *
import nibabel as nib

import platform as _platform
basePath = 'E:/Workshop' if _platform.system() == 'Windows' else '/mnt/e/Workshop'

# Standard organ-segment color map (CT-ORG convention).
# Keys are segment numbers; values are (R, G, B) in [0, 1].
SEGMENT_COLORS = {
    1: (0.78, 0.24, 0.18),   # liver        — dark red
    2: (0.96, 0.76, 0.26),   # bladder      — amber
    3: (0.55, 0.82, 0.94),   # lungs        — sky blue
    4: (0.40, 0.65, 0.30),   # kidneys      — green
    5: (0.95, 0.95, 0.90),   # bone         — off-white
    6: (0.85, 0.55, 0.75),   # brain        — pink
}


def _segment_default_color(segment_key):
    """Return the default (R, G, B) for a segment number, or a stable fallback."""
    try:
        seg = int(segment_key)
    except (ValueError, TypeError):
        seg = -1
    if seg in SEGMENT_COLORS:
        return SEGMENT_COLORS[seg]
    # Deterministic fallback for unknown segments
    import hashlib
    h = hashlib.md5(str(segment_key).encode()).digest()
    return (h[0] / 255.0, h[1] / 255.0, h[2] / 255.0)


class ControlPanel():
    
    def __init__(self):
        '''
        Constructor
        '''
        #QObject.__init__(self)
        
        self.v3d = Panda3DDisplayWindow(self)

        self.listener = threading.Thread(target=self.Listener)
        self.listener.start()

        self.GuiControlsMap = defaultdict(lambda:None)

        self.newControlsList = []
        self.gui = threading.Thread(target=self.LaunchControlPanelGui)
        self.gui.start()

        #self.basePath = basePath + '/Data/HeavyData/LNDb_dataset/proc/BronchliDetection/'
        #self.basePath = basePath + '/Data/HeavyData/LNDb_dataset/proc/BronchliDetection/'
        #self.basePath = basePath + '/Data/testData/'
        self.basePath = basePath + '/Data/HeavyData/Ct_Segmentation/PKG - CT-ORG/CT-ORG/OrganSegmentations'
        
        
        self.v3d.run()
        self.v3d.show()

    def ExitCalled(self):
        self.server.stop()
        #self.gui.stop()
        os._exit(os.EX_OK)
        #sys.exit()

    def Listener(self):

        def ModifyObjectCommand(params):
            self.ModifyObjectCommand(UnPackCommand(params))
            return
        
        def AddObjectCommand(params):
            self.AddObjectCommand(UnPackCommand(params))
            return

        def AddLine(p1, p2, color = (1,1,1), objectName = 'default'):
            self.AddLine(p1, p2, color, objectName)
            return 
        
        def AddPoint(p1, color = (1,1,1), objectName = 'default'):
            self.AddPoint(p1, color, objectName)
            return 

        def Clear(objectName = 'default'):
            self.Clear(objectName)
            return

        def LoadVolume(filename, fileType='auto', objectName=None):
            self.LoadVolume(filename, fileType, objectName)
            return

        self.server = RPCServer()
        self.server.registerMethod(ModifyObjectCommand)
        self.server.registerMethod(AddObjectCommand)
        self.server.registerMethod(AddLine)
        self.server.registerMethod(AddPoint)
        self.server.registerMethod(Clear)
        self.server.registerMethod(LoadVolume)
        self.server.run()   
        print('run passed')     
        pass

    def ModifyObjectCommand(self, unpackedParams):
        objectName = 'default'
        if('objectName' in unpackedParams.keys()):
            objectName = unpackedParams['objectName']

        p3dObj = self.v3d.GetP3dObj(objectName)
        if(p3dObj is None):
            #p3dObj = self.EnsureObject(objectName)
            print('ModifyObjectCommand called, but no object found with name ' + str(objectName))
            return 
        
        renderer = Renderer()  
        renderer.ModifyCommand(unpackedParams, p3dObj)
        return

    def AddObjectCommand(self, unpackedParams):
        objectName = 'default'
        if('objectName' in unpackedParams.keys()):
            objectName = unpackedParams['objectName']

        p3dObj = self.v3d.GetP3dObj(objectName)
        if(p3dObj is None):
            p3dObj = self.EnsureObject(objectName)
        
        renderer = Renderer()  
        renderer.AddCommand(unpackedParams, p3dObj)
        return
    
    def AddLine(self, p1, p2, color = (1,1,1), objectName = 'default'):
        p3dObj = self.v3d.GetP3dObj(objectName)
        if(p3dObj is None):
            p3dObj = self.EnsureObject(objectName)

        renderer = Renderer()
        renderer.AddLine( p1, p2, color, p3dObj)
        return
    
    def EnsureObject(self, objectName):
        qt.QMetaObject.invokeMethod(self.dc, "ensureObject" ,qt.Qt.QueuedConnection, qt.Q_ARG(str, objectName))
        time.sleep(0.1)
        p3dObj = self.v3d.GetP3dObj(objectName)
        return p3dObj

    def AddPoint(self, p1, color = (1,1,1), objectName = 'default'):
        print('v3dAddPoint called with ' + str((p1, color, objectName)))
        return 

    def Clear(self, objectName = 'default'):
        print('v3dClear called with ' + str((objectName)))
        qt.QMetaObject.invokeMethod(self.dc, "clear" ,qt.Qt.QueuedConnection)
        time.sleep(0.1)
        return

    def LoadVolume(self, filename, fileType='auto', objectName=None):
        """Load volumetric data from a file path sent via RPC.

        fileType: 'auto' (detect from extension), 'npy', 'npy_dict', 'nii.gz', 'pointcloud'
        objectName: display name (defaults to filename stem)
        """
        print(f'LoadVolume called: {filename}, type={fileType}')

        if not os.path.exists(filename):
            print(f'LoadVolume error: file not found: {filename}')
            return

        if objectName is None:
            # Extract stem from path
            base = os.path.basename(filename)
            objectName = os.path.splitext(base)[0]
            if objectName.endswith('.nii'):
                objectName = objectName[:-4]

        if fileType == 'auto':
            if filename.endswith('.nii.gz'):
                fileType = 'nii.gz'
            elif filename.endswith('.npy'):
                fileType = 'npy'
            else:
                print(f'LoadVolume error: cannot detect type for {filename}')
                return

        renderer = Renderer()

        if fileType == 'nii.gz':
            nii_img = nib.load(filename)
            nodeComponents = renderer.CreateNiiGzMCLSurfaceFast(nii_img, name=objectName)
            if nodeComponents is None:
                print(f'LoadVolume error: failed to create surface from {filename}')
                return
            qt.QMetaObject.invokeMethod(
                self.dc, "addDisplayComponent", qt.Qt.QueuedConnection,
                qt.Q_ARG(str, objectName), qt.Q_ARG(object, nodeComponents))
            time.sleep(0.1)

        elif fileType == 'npy_dict':
            npDict = np.load(filename, allow_pickle=True)
            createdNames, createdObjs, createdKeys = renderer.CreateObjectFromNpDict(npDict, objectName)
            if createdObjs is None:
                print(f'LoadVolume error: failed to create objects from {filename}')
                return
            for cn, co in zip(createdNames, createdObjs):
                qt.QMetaObject.invokeMethod(
                    self.dc, "addDisplayComponent", qt.Qt.QueuedConnection,
                    qt.Q_ARG(str, cn), qt.Q_ARG(object, co))
                time.sleep(0.1)

        elif fileType == 'npy':
            scan = np.load(filename)
            nodeComponents = renderer.CreateMCLSurfaceFast(scan, name=objectName)
            if nodeComponents is None:
                print(f'LoadVolume error: failed to create surface from {filename}')
                return
            qt.QMetaObject.invokeMethod(
                self.dc, "addDisplayComponent", qt.Qt.QueuedConnection,
                qt.Q_ARG(str, objectName), qt.Q_ARG(object, nodeComponents))
            time.sleep(0.1)

        elif fileType == 'pointcloud':
            scan = np.load(filename).astype(np.single)
            nodeComponents = renderer.CreatePointCloudFast(scan, 0.001, name=objectName)
            if nodeComponents is None:
                print(f'LoadVolume error: failed to create point cloud from {filename}')
                return
            qt.QMetaObject.invokeMethod(
                self.dc, "addDisplayComponent", qt.Qt.QueuedConnection,
                qt.Q_ARG(str, objectName), qt.Q_ARG(object, nodeComponents))
            time.sleep(0.1)
        else:
            print(f'LoadVolume error: unknown fileType {fileType}')
            return

        print(f'LoadVolume: loaded {objectName} from {filename}')
        return

    def LaunchControlPanelGui(self):
        #global v3d
        self.app = QApplication([])
        self.window = QWidget()
        self.window.move(100, 100)
        #self.layout = QVBoxLayout()
        self.layoutMain = QVBoxLayout()
        self.layout = QVBoxLayout()

        lightButton = QPushButton('Light')
        #but1.setCheckable(True)
        lightButton.clicked.connect(self.lightAction)
        self.layoutMain.addWidget(lightButton)

        loadMarchingCubeData = QPushButton('LoadMarchingCubeData')
        loadMarchingCubeData.clicked.connect(self.loadMarchingCubeDataAction)
        self.layoutMain.addWidget(loadMarchingCubeData)


        loadNiiGzButton = QPushButton('LoadNiiGz_MarchingCube')
        loadNiiGzButton.clicked.connect(self.loadNiGzAction)
        self.layoutMain.addWidget(loadNiiGzButton)

        loadScanButton = QPushButton('LoadScan_MarchingCube')
        loadScanButton.clicked.connect(self.loadScanAction)
        self.layoutMain.addWidget(loadScanButton)

        opcButton = QPushButton('OrientedPointCloud')
        opcButton.clicked.connect(self.RenderOrientedPointCloud)
        self.layoutMain.addWidget(opcButton)

        clearButton = QPushButton('ClearData')
        clearButton.clicked.connect(self.ClearAllObjects)
        self.layoutMain.addWidget(clearButton)
        
        self.sl = QSlider(Qt.Horizontal)
        self.sl.setMinimum(0)
        self.sl.setMaximum(100)
        self.sl.setValue(50)
        self.sl.setTickPosition(QSlider.TicksBelow)
        self.sl.setTickInterval(100)
        self.sl.valueChanged.connect(self.alphaValueChanged)
        self.layoutMain.addWidget(self.sl)

        # Scrollable area for layer controls
        self.scrollArea = QScrollArea()
        self.scrollArea.setWidgetResizable(True)
        self.scrollArea.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scrollArea.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scrollWidget = QWidget()
        self.scrollWidget.setLayout(self.layout)
        self.scrollArea.setWidget(self.scrollWidget)
        self.layoutMain.addWidget(self.scrollArea, 1)  # stretch=1 so it takes remaining space

        self.window.setLayout(self.layoutMain)
        self.window.setMinimumSize(280, 500)
        self.window.resize(300, 700)
        self.window.show()
        
        self.dc = DelayedCaller(self)

        #renderer = Renderer()
        #emptyObject = renderer.CreateEmpty3DObject('default')
        #self.AddDisplayComponentGuiControls('default', emptyObject)

        self.app.exec_()

        pass
        
    def RenderOrientedPointCloud(self):
        w = QWidget()
        fname = QFileDialog.getOpenFileName(w,  "load scan", self.basePath, filter="npy files (*.npy)")
        print(str(fname))

        p1 = fname[0].rfind('/')
        compName = fname[0][p1:-4]

        scan = np.load(fname[0])
        scan = scan.astype(np.single)
        renderer = Renderer()
        try:
            nodeComponents = renderer.CreatePointCloudFast(scan, 0.001, name = compName)
            if(nodeComponents is None):
                return 
            
        except Exception as e:
            print(e)
            return
        self.AddDisplayComponentGuiControls(compName, nodeComponents);
        #self.AddDisplayComponentGuiControls(compName, node);
        #self.v3d.setVoxelSize(fname[0][p1:-4], 3, 1)
        self.v3d.setLightState(True);
        return 

    def loadMarchingCubeDataAction(self):
        w = QWidget()
        fname = QFileDialog.getOpenFileName(w,  "load marchingCubeData", self.basePath, filter="numpy dict  (*.npy)")
        print(str(fname))

        p1 = fname[0].rfind('/')
        npDict = np.load(fname[0], allow_pickle=True)

        compName = fname[0][p1:-4]

        renderer = Renderer()
        createdNames, createdObjs, createdKeys = renderer.CreateObjectFromNpDict(npDict,  compName)

        if(createdObjs is None):
            return

        for cn, co, ck in zip(createdNames, createdObjs, createdKeys):
            default_rgb = _segment_default_color(ck)
            self.AddDisplayComponentGuiControls(cn, co, default_color=default_rgb)
            self.v3d.setLightState(True)

        return

    def loadNiGzAction(self):
        w = QWidget()
        fname = QFileDialog.getOpenFileName(w,  "load scan", self.basePath, filter="NiiGz files (*.nii.gz)")
        print(str(fname))

        p1 = fname[0].rfind('/')
        nii_img  = nib.load(fname[0])

        compName = fname[0][p1:-4]
        
        renderer = Renderer()
        nodeComponents = renderer.CreateNiiGzMCLSurfaceFast(nii_img,  compName)
        if(nodeComponents is None):
            return 
        
        #self.v3d.setRenderedNode('fullScan', node);    
        self.AddDisplayComponentGuiControls(compName, nodeComponents);
        self.v3d.setLightState(True);
        return 


    def loadScanAction(self):
        #fname = QFileDialog.getOpenFileName(self.window, 'Select Scan', self.basePath)
        w = QWidget()
        fname = QFileDialog.getOpenFileName(w,  "load scan", self.basePath, filter="npy files (*.npy)")
        print(str(fname))

        p1 = fname[0].rfind('/')
        scan = np.load(fname[0])

        compName = fname[0][p1:-4]
        
        renderer = Renderer()
        nodeComponents = renderer.CreateMCLSurfaceFast(scan,  compName)
        if(nodeComponents is None):
            return 
        #self.v3d.setRenderedNode('fullScan', node);    
        self.AddDisplayComponentGuiControls(compName, nodeComponents);
        self.v3d.setLightState(True);
        return 
    
    def lightAction(self):
        self.v3d.setLight()
        
    def alphaValueChanged(self):
        #self.v3d.setAlphaValue(self.sl.value()/100.0)
        return
        
    def AddDisplayComponentGuiControls(self, name, p3dObj, default_color=None):
        displayComponent = DisplayComponentGuiControls(name, p3dObj, self.v3d,
                                                       default_color=default_color)
        self.GuiControlsMap[name] = displayComponent
        self.layout.addWidget(displayComponent)
        return
    
    def ClearAllObjects(self):
        while self.layout.count():
            child = self.layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
                
        self.v3d.RemoveAllNodes()
        return

class DelayedCaller(qt.QObject):
    def __init__(self, controlPanel):
        super().__init__(controlPanel.window)
        self.controlPanel = controlPanel
        
    @qt.pyqtSlot(str, result=int)
    def ensureObject(self, objectName):
        namedNode = self.controlPanel.v3d.getNamedNode(objectName)
        if(namedNode is None):
            #create one
            renderer = Renderer()
            emptyObject = renderer.CreateEmpty3DObject(objectName)
            self.controlPanel.AddDisplayComponentGuiControls(objectName, emptyObject)
            print('object created : ' + objectName)       
        return 0
    
    @qt.pyqtSlot(result=int)
    def clear(self):
        self.controlPanel.ClearAllObjects()

        return 0

    @qt.pyqtSlot(str, object, result=int)
    def addDisplayComponent(self, objectName, nodeComponents):
        self.controlPanel.AddDisplayComponentGuiControls(objectName, nodeComponents)
        self.controlPanel.v3d.setLightState(True)
        return 0
        
class DisplayComponentGuiControls(QWidget):
    def __init__(self, name, p3dObj, v3dReference, default_color=None):
        super(DisplayComponentGuiControls, self).__init__()

        print('adding GUI' + name + str(p3dObj))
        self.v3dReference = v3dReference

        self.name = name

        #name, node, geom, vdata, triangles, points, lines
        self.nodeComponents = p3dObj



        self.v3dReference.AddNamedComponents(name, p3dObj)

        # Apply default color if provided, otherwise neutral grey
        if default_color is not None:
            self.rgb = default_color
        else:
            self.rgb = (0.78, 0.78, 0.78)
        self.v3dReference.setColor(name, self.rgb[0], self.rgb[1], self.rgb[2])

        self.newColorButton = QPushButton('C')
        self.newColorButton.setFixedWidth(28)
        self.newColorButton.setToolTip('Pick color')
        self.newColorButton.clicked.connect(self.NewColor)
        # Set button background to show current color
        qc = QColor(int(self.rgb[0]*255), int(self.rgb[1]*255), int(self.rgb[2]*255))
        self.newColorButton.setStyleSheet(
            f'background-color: {qc.name()}; border: 1px solid #888;'
        )

        self.checkBox = QCheckBox(name, self)
        self.checkBox.stateChanged.connect(self.checkBoxClicked)

        self.sl = QSlider(Qt.Horizontal)
        self.sl.setMinimum(0)
        self.sl.setMaximum(100)
        self.sl.setValue(50)
        self.sl.setTickPosition(QSlider.TicksBelow)
        self.sl.setTickInterval(100)
        self.sl.valueChanged.connect(self.sliderValueChanged)

        topRow = QHBoxLayout()
        topRow.addWidget(self.checkBox, 1)
        topRow.addWidget(self.newColorButton, 0)

        layout = QVBoxLayout()
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        layout.addLayout(topRow)
        layout.addWidget(self.sl)

        self.setLayout(layout)
        self.checkBox.setChecked(True)
        return
    
    
    def sliderValueChanged(self):
        self.v3dReference.setAlphaValue(self.name, self.sl.value()/100.0)
        self.checkBox.setChecked(True)
        return
    
    def checkBoxClicked(self):
        if(self.checkBox.isChecked()):
            self.v3dReference.setAlphaValue(self.name, self.sl.value()/100.0)
        else:
            self.v3dReference.setAlphaValue(self.name, 0)
        return 
    
    def NewColor(self):
        initial = QColor(
            int(self.rgb[0] * 255) if hasattr(self, 'rgb') else 200,
            int(self.rgb[1] * 255) if hasattr(self, 'rgb') else 200,
            int(self.rgb[2] * 255) if hasattr(self, 'rgb') else 200,
        )
        color = QColorDialog.getColor(initial, self, f'Pick color for {self.name}')
        if color.isValid():
            self.rgb = (color.redF(), color.greenF(), color.blueF())
            self.v3dReference.setColor(self.name, self.rgb[0], self.rgb[1], self.rgb[2])
            self.newColorButton.setStyleSheet(
                f'background-color: {color.name()}; border: 1px solid #888;'
            )
      
        
if __name__ == '__main__':
    cp = ControlPanel()
    pass
