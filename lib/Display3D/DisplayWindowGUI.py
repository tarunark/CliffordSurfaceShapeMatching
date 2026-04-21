'''
Created on 1 Feb 2020

@author: tarunark
'''
import numpy as np
from numpy import random as rnd
import sys

from direct.showbase.ShowBase import ShowBase, DirectObject
from direct.showbase.Loader import Loader
from direct.showbase.ShowBase import GeomVertexArrayFormat, GeomPoints, Geom, GeomNode, GeomVertexFormat, GeomVertexData, GeomVertexWriter, GeomTriangles,DirectionalLight, PointLight, GeomVertexArrayData, GeomLines
from panda3d.core import TransparencyAttrib
from skimage.measure import marching_cubes
from skimage.segmentation import flood_fill, watershed
import matplotlib.pyplot as plt 
import threading
from panda3d.core import Thread as pandaThread
from collections import defaultdict
from Renderer import Renderer

from scipy import ndimage as ndi

import datetime, time

class Panda3DDisplayWindow(ShowBase):

    def __init__(self, mainAppRef):
        ShowBase.__init__(self)
        #Renderer.loader = Loader(self)
        #self.run()

        self.mainAppRef = mainAppRef

        self.setBackgroundColor(1, 1, 1)

        self.lastNow = time.time()
    
        self.disableMouse()
        self.lightOn=False
        self.plnp = None

        self.scenex=0
        self.sceney=0
        self.scenez=0
        
        self.count = 0
        
        self.p3dObjDict = defaultdict(lambda:None)
        
        #self.tm = MouseLis()
        
        self.accept('mouse1', self.mouseClick, ['m1-dn'] )
        self.accept('mouse3', self.mouseClick, ['m3-dn'])
        self.accept('mouse1-up', self.mouseClick, ['m1-up'] )
        self.accept('mouse3-up', self.mouseClick, ['m3-up'])
        self.accept('wheel_up', self.mouseClick, ['w-up'])
        self.accept('wheel_down', self.mouseClick, ['w-dn'])
        
        self.oldx = 0
        self.oldy = 0
        self.m1dn = False
        self.m3dn = False

        self.taskMgr.add(self.trackMousePointer, "foobar")
        self.exitFunc = self.exitFuncCallback

        
        renderer = Renderer()
        
        axisNode, name = renderer.CreateAxisFrame2(1000)
        scene1 = self.render.attachNewNode(axisNode)
        scene1.setTransparency(TransparencyAttrib.MAlpha)

        self.camera.setPos(200, -500, 200)
        self.camera.lookAt(0, 0, 0)


        pass
        
    def exitFuncCallback(self):
        print('Exit 3d window called')  
        self.mainAppRef.ExitCalled()
        sys.exit()

    def mouseClick(self, a):

        self.now = time.time()
        dNow = self.now - self.lastNow

        if('m1-dn' in a):
            self.m1dn=True
            if(dNow<.1):
                self.centerOnDoubleClick()
        
        if('m1-up' in a):
            self.m1dn=False
            
        if('m3-dn' in a):
            self.m3dn=True
            
        if('m3-up' in a):
            self.m3dn=False
            
        if('w-up' in a):
            self.zoomScene(1)
            
        if('w-dn' in a):
            self.zoomScene(-1)

        self.lastNow = self.now 

    def trackMousePointer(self, task):
        md = self.win.getPointer(0)
        x = md.getX()
        y = md.getY()
        
        if(x != self.oldx or y != self.oldy):
            dx = x - self.oldx
            dy = y - self.oldy

            if(self.m1dn):
                self.rotateScene(dx, dy)
            
            if(self.m3dn):
                self.panScene(dx, dy)
            
        self.oldx = x
        self.oldy = y
        return task.cont 
    
    def centerOnDoubleClick(self):
        for k in self.p3dObjDict.keys():
            component = self.p3dObjDict[k]['nodePath']
            if(component is not None):
                x,y,z = component.getPos()
                print((x,y,z))
                component.setPos(x-self.scenex, y-self.sceney, z-self.scenez)
        
        self.scenex=0
        self.sceney=0
        self.scenez=0
        self.camera.lookAt(self.scenex, self.sceney, self.scenez)
        pass


    def rotateScene(self, screenDx, screenDy):
        
        if(np.abs(screenDx) < np.abs(screenDy)):
            screenDx = 0
        else:
            screenDy = 0
        
        x,y,z = self.camera.getPos()
        h,p,r = self.camera.getHpr()
        
        x = x - self.scenex
        y = y - self.sceney
        z = z - self.scenez

        #print((x,y,z))
        #print((h,p,r))

        dxy = np.sqrt(x*x + y*y)
        dz = np.sqrt(dxy*dxy + z*z)

        axy = np.arctan2(y, x)
        axz = np.arctan2(z, dxy)

        x1 = self.scenex + dxy * np.cos(axy - screenDx *0.01)
        y1 = self.sceney + dxy * np.sin(axy - screenDx *0.01)
        z1 = self.scenez + dz * np.sin(axz + screenDy *0.01)

        self.camera.setPos(x1, y1, z1)
        self.camera.lookAt(self.scenex, self.sceney, self.scenez)

        #scx, scy, scz = self.modelObjectlist.rotateScene(screenDx, screenDy)
        #self.camera.lookAt(scx, scy, scz)
        return
    
    def panScene(self, screenDx, screenDy):
        if(np.abs(screenDx) < np.abs(screenDy)):
            screenDx = 0
        else:
            screenDy = 0
        
        x,y,z = self.camera.getPos()
        h,p,r = self.camera.getHpr()
        
        dx = x - self.scenex
        dy = y - self.sceney
        dz = z - self.scenez

        #print((x,y,z))
        #print((h,p,r))

        dxy = np.sqrt(dx*dx + dy*dy)
        ddz = np.sqrt(dxy*dxy + dz*dz)

        axy = np.arctan2(dy, dx)
        axz = np.arctan2(dz, dxy)

        self.scenex = x - dxy * np.cos(axy + screenDx *0.01)
        self.sceney = y - dxy * np.sin(axy + screenDx *0.01)
        self.scenez = z - ddz * np.sin(axz - screenDy *0.01)

        #self.camera.setPos(x1, y1, z1)
        self.camera.lookAt(self.scenex, self.sceney, self.scenez)

        #scx, scy, scz = self.modelObjectlist.rotateScene(screenDx, screenDy)
        #self.camera.lookAt(scx, scy, scz)
        return 

    def zoomScene(self, dr):
        ds = 1.0 - dr*0.1

        x,y,z = self.camera.getPos()
        h,p,r = self.camera.getHpr()
        
        x = x - self.scenex
        y = y - self.sceney
        z = z - self.scenez

        #print((x,y,z))
        #print((h,p,r))

        dxy = np.sqrt(x*x + y*y)
        dz = np.sqrt(dxy*dxy + z*z)

        axy = np.arctan2(y, x)
        axz = np.arctan2(z, dxy)

        x1 = self.scenex + ds * dxy * np.cos(axy )
        y1 = self.sceney + ds * dxy * np.sin(axy )
        z1 = self.scenez + ds * dz * np.sin(axz )

        self.camera.setPos(x1, y1, z1)
        self.camera.lookAt(self.scenex, self.sceney, self.scenez)

        #self.modelObjectlist.zoomScene(dr)
        pass

    def setLightState(self, state):
        if(state != self.lightOn):
            self.setLight() 

    def setLight(self):
        if(self.plnp==None):
            self.plight = PointLight('plight')
            self.plight.setColor((0.9, 0.9, 0.9, 1))
            self.plnp = self.render.attachNewNode(self.plight)
            self.plnp.setPos(1000, 1000, 1000)


            self.plight2 = PointLight('plight')
            self.plight2.setColor((0.9, 0.9, 0.9, 1))
            self.plnp2= self.render.attachNewNode(self.plight2)
            self.plnp2.setPos(-1000, -1000, -1000)

            self.plight3 = PointLight('plight')
            self.plight3.setColor((0.9, 0.9, 0.9, 1))
            self.plnp3 = self.render.attachNewNode(self.plight3)
            self.plnp3.setPos(-1000, 1000, 1000)


            self.plight4 = PointLight('plight')
            self.plight4.setColor((0.9, 0.9, 0.9, 1))
            self.plnp4= self.render.attachNewNode(self.plight4)
            self.plnp4.setPos(1000, -1000, -1000)

        
        if(not self.lightOn):
            self.render.setLight(self.plnp)
            self.render.setLight(self.plnp2)
            #for scene in self.scenes:
            #    scene.setLight(self.plnp)
            self.lightOn=True
        else:
            self.render.clearLight(self.plnp)
            self.render.clearLight(self.plnp2)
            #for scene in self.scenes:
            #    scene.clearLight(self.plnp)
            self.lightOn=False
        
        pass

    def RemoveAllNodes(self):
        #self.render.removeNode()
        print('RemoveAllNodes called')
        for k in self.p3dObjDict.keys():
            #self.p3dObjDict[k]['node'].
            self.p3dObjDict[k]['nodePath'].removeNode()
            
        self.p3dObjDict = defaultdict(lambda:None)
        pass

    def AddNamedComponents(self, name, p3dObj):
        #name, node, geom, vdata, triangles, points, lines
        node = p3dObj['node']

        

        if(type(node) is GeomNode):
            scene = self.render.attachNewNode(node)
        else:
            scene = node

        p3dObj['nodePath']  = scene
        p3dObj['nodePath'].setRenderModeWireframe()
        self.p3dObjDict[name] = p3dObj

        scene.setTransparency(TransparencyAttrib.MAlpha)
        scene.reparentTo(self.render)
        
        #if(len(self.p3dObjDict.keys())<2):
        #    renderer = Renderer()
        #    axisNode, name = renderer.CreateAxisFrame2(1000)
        #    scene1 = self.render.attachNewNode(axisNode)
        #    scene1.setTransparency(TransparencyAttrib.MAlpha)

        #    self.camera.setPos(0, -500, 0)
        #    self.camera.lookAt(0, 0, 0)
        
        #self.scene.setPos(-8, 42, 0)

        
    def setAlphaValue(self, name, value):
        component = self.p3dObjDict[name]['nodePath']
        if(component is not None):
            component.setAlphaScale(value)

    def setColor(self, name, r, g, b):
        component = self.p3dObjDict[name]['nodePath']
        if(component is not None):
            component.setColor(r, g, b, 1, 1)

    def setVoxelSize(self, name, sz, p):
        component = self.p3dObjDict[name]['nodePath']
        if(component is not None):
            component.setRenderModeThickness(sz, p)

    def GetP3dObj(self, name):
        return self.p3dObjDict[name]

    def getNamedNode(self, name):
        result = None
        p3dObj = self.p3dObjDict[name]
        if(p3dObj is None):
            return None
        nodePath = p3dObj['nodePath']
        if(nodePath is not None):
            result = nodePath.node()
        return result
         

