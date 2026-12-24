from experiments.navigation.episodes import *
from experiments.navigation.paired import compare
def launch(mode):
    if mode=='core':
        print(episodes(('probe','eval',seeds[0],'dense','SafeDyn',0,0,1.35,'base',1.)))
        dispatch([('ablate',s,sc,0,k) for s in seeds for sc in RISK for k in range(20)],'ablate',fixed,fixed_header,16)
        dispatch([(s,sc,b,(a*50+j*5+b)%160) for a,s in enumerate(seeds) for j,sc in enumerate(cases) for b in range(5)],'paired',compare,fixed_header[:-4]+['lost','initial_near'],16)
        for tag,ids in [('planning',seeds),('low',seeds),('holdout',list(range(81001,81031)))]:
            dispatch([(tag,'eval',s,sc,m,(a*3+j+(70 if tag=='holdout' else 0))%160,0,1.35,'base',.5 if m=='Tuned' else 1.) for a,s in enumerate(ids) for j,sc in enumerate(['dense','narrow','blocked']) for m in ['Fixed','Tuned','NoRecovery','SafeDyn']],tag,episodes,header,18)
    if mode=='coverage':
        dispatch([('coverage','eval',s,cases[j],'SafeDyn',(a*8+j)%160,0,1.35,stress,1.) for stress in ['base','noise','dropout','confidence','delay'] for a,s in enumerate(seeds) for j in range(8)],'coverage',episodes,header,18)
    if mode=='main':
        dispatch([('main','eval',s,sc,'SafeDyn',(a*50+j*5+src)%160,src,1.35,'base',1.) for a,s in enumerate(seeds) for j,sc in enumerate(cases) for src in range(5)],'main',episodes,header,18)
if __name__=='__main__':
    for mode in sys.argv[1:]:launch(mode)
