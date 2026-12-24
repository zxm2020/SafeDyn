from src.common import *
from collections import defaultdict
if __name__=='__main__':
    rng=np.random.default_rng(20261222)
    routes={}
    seen=set()
    for split,count,each,key in [('val_unseen',10,16,'eval'),('train',5,8,'cal')]:
        file=Path(f'src/ETPNav/data/datasets/R2R_VLNCE_v1-2_preprocessed/{split}/{split}.json.gz')
        with gzip.open(file) as fh:episodes=json.load(fh)['episodes']
        by=defaultdict(dict)
        for r in episodes:
            if len(r['reference_path'])>=2:by[r['scene_id']].setdefault(str(r['trajectory_id']),r)
        scenes=sorted(by,key=lambda s:(-len(by[s]),s))[:count]
        assert len(scenes)==count and not seen.intersection(scenes)
        seen.update(scenes)
        routes[key]=[]
        for s in scenes:
            each = (19 if s==scenes[0] else 13 if s==scenes[-1] else 16) if key=="eval" else 8
            ids=sorted(by[s])
            assert len(ids)>=each
            for uid in rng.choice(ids,size=each,replace=False):
                r=by[s][uid]
                routes[key].append({k:r[k] for k in ['episode_id','trajectory_id','scene_id','reference_path','start_position','goals','instruction','start_rotation']})
    Path('inputs/routes.json').write_text(json.dumps(routes))
    print('route assignments',[(k,len(v)) for k,v in routes.items()])
