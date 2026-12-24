"""Post-hoc matched-priority control. Keep the Synchronous zero-speed first choice exactly."""
from experiments.deadline import authorization as M
from experiments.deadline import stress as S
from experiments.deadline import benchmark as R
from experiments.deadline.authorization import *
import inspect
src=inspect.getsource(M.emergency)
src=replace(src,"    if speed>0 and speed<p.v:","    if speed==0:options.insert(0,(0.,0.))\n    if speed>0 and speed<p.v:")
exec(src,vars(M))
if __name__=='__main__':
    if len(sys.argv)>1:
        S.simulate('same_delay',[(s,'Async',l,d) for s in seeds for l in range(4) for d in [0,75,85,95,100,130]],S.delay,'seed arm level inject tick schedule t0 cert esc decision enter validated write end reason path miss v w')
    else:
        for co,ss in [('original',seeds),('fresh',list(range(121001,121011)))]:
            R.batch('same_'+co,[('Async',co,s,f,l) for s in ss for f in range(6) for l in range(3)])
    print('equal_priority_done')
