from experiments.deadline.benchmark import *
if __name__=='__main__':
    batch('pressure',[('Reserve','pressure',s,f,l) for s in seeds+list(range(90001,90011)) for f in range(6) for l in range(3)])
