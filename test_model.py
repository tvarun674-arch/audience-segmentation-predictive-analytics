import numpy as np
import pandas as pd
from model import run
from streamlit.testing.v1 import AppTest

def test_models():
    m,t=run(n=500)
    assert len(t)==500
    assert set(t.cluster)=={0,1,2}
    assert np.isfinite(t[["pc1","pc2"]]).all().all()
    assert 0<m["silhouette"]<=1
    assert m["davies_bouldin"]>0
    assert .5<m["roc_auc"]<=1
    assert 0<m["f1"]<=1
    assert 0<m["pca_variance"]<=1

def test_reproducibility():
    a,x=run(n=500,seed=42)
    b,y=run(n=500,seed=42)
    pd.testing.assert_frame_equal(x,y)
    for key in a:
        assert np.isclose(a[key],b[key])

def test_dashboard():
    app=AppTest.from_file("app.py",default_timeout=120).run()
    assert not app.exception
    app.slider[0].set_value(500)
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric)==5
    assert len(app.dataframe)==1
    app.radio[0].set_value("DBSCAN").run()
    assert not app.exception
