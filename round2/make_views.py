from pathlib import Path
# Reuse the unchanged model and perturbation protocol. The displacements only change observation locations.
base=Path("round2")
for part in range(1,5):
    root=base/f'views{part}'
    root.mkdir(exist_ok=True)
    rd=Path("src/render.py").read_text().replace('inputs/obs',str(root))
    rd=rd.replace("st.position=r['start_position']",f"""ref=np.array(r['reference_path'],float)
                arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ref,axis=0),axis=1))]
                at=arc[-1]*{part}/5
                xyz=np.array([np.interp(at,arc,v) for v in ref.T])
                st.position=sim.pathfinder.snap_point(xyz)
                assert np.isfinite(st.position).all()""")
    assert "at=arc" in rd
    (base/f'render{part}.py').write_text(rd)
    pol=Path("src/policy.py").read_text().replace('inputs/obs',str(root)).replace('results/etp.csv',f'round2/etp{part}.csv').replace('20261222',str(20261222+part))
    assert 'results/etp' not in pol and str(root) in pol
    (base/f'policy{part}.py').write_text(pol)
