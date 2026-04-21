# Needed imports
import json
import socket
import inspect
from threading import Thread
import numpy as np
import traceback
SIZE = 32096000
# rpc.py
class RPCServer:
    def __init__(self, host:str='127.0.0.1', port:int=8080) -> None:
        self.host = host
        self.port = port
        self.address = (host, port)
        self._methods = {}

    def registerMethod(self, function) -> None:
        try:
            self._methods.update({function.__name__ : function})
        except:
            raise Exception('A non function object has been passed into RPCServer.registerMethod(self, function)')        
        
    def registerInstance(self, instance=None) -> None:
        try:
            # Regestring the instance's methods
            for functionName, function in inspect.getmembers(instance, predicate=inspect.ismethod):
                if not functionName.startswith('__'):
                    self._methods.update({functionName: function})
        except:
            raise Exception('A non class object has been passed into RPCServer.registerInstance(self, instance)')        
    def stop(self):
        self.isRunning = False
        pass

    def __handle__(self, client:socket.socket, address:tuple) -> None:
        #print(f'Managing requests from {address}.')
        
        while True:
            try:
                functionName, args, kwargs = json.loads(client.recv(SIZE).decode())
            except: 
                print(f'! Client {address} disconnected.')
                break
            # Showing request Type
            #print(f'> {address} : {functionName}({args})')

            try:
                response = self._methods[functionName](*args, **kwargs)
            except Exception as e:
                print(traceback.format_exc())
                # Send back exeption if function called by client is not registred 

                client.sendall(json.dumps(str(e)).encode())
            else:
                client.sendall(json.dumps(response).encode())

        #print(f'Completed requests from {address}.')
        client.close()        
    
    def run(self) -> None:
        
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(self.address)
            sock.listen()

            print(f'+ Server {self.address} running')
            self.isRunning = True
            while self.isRunning:
                try:
                    client, address = sock.accept()

                    Thread(target=self.__handle__, args=[client, address]).start()

                except KeyboardInterrupt:
                    print(f'- Server {self.address} interrupted')
                    break        

    pass

class RPCClient:
    def __init__(self, host:str='localhost', port:int=8080) -> None:
        self.__sock = None
        self.__address = (host, port)                


    def connect(self):
        try:
            self.__sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.__sock.connect(self.__address)
        except EOFError as e:
            print(e)
            raise Exception('Client was not able to connect.')
    
    def disconnect(self):
        try:
            self.__sock.close()
        except:
            pass        

    def __getattr__(self, __name: str):
        def excecute(*args, **kwargs):
            self.__sock.sendall(json.dumps((__name, args, kwargs)).encode())
            
            response = json.loads(self.__sock.recv(SIZE).decode())
   
            return response
        
        return excecute        
    

def Np2Json(arr):
    npWrap = {}
    npWrap['_unpack'] = True
    npWrap['shape'] = arr.shape
    npWrap['dtype'] = str(arr.dtype)
    npWrap['payload'] = arr.flatten().tolist()
    
    #print(npWrap)
    #return json.dumps(npWrap)
    return npWrap
    
def Json2Np(npWrap):
    #npWrap = json.loads(jsonStr)
    return np.array(npWrap['payload']).reshape(npWrap['shape']).astype(np.dtype(npWrap['dtype'])) 
    

def PackCommand(command):
    for k in command.keys():
        if(type(command[k]) is dict):
            command[k] = PackCommand(command[k])
        if(str(type(command[k])) in "<class 'numpy.ndarray'>"):
            command[k] = Np2Json( command[k])
    return command

def UnPackCommand(command):
    #print('unpack command')
    for k in command.keys():
        #print(k)
        #print(type(command[k]))
        if(type(command[k]) is dict):
            #print('isDict')
            if('_unpack' in command[k].keys()):
                #print('has _unpack')
                command[k] = Json2Np(command[k])
            else:
                command[k] = UnPackCommand(command[k])
    return (command)

