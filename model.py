import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans,DBSCAN
from sklearn.metrics import silhouette_score,davies_bouldin_score,roc_auc_score,f1_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier

def run(n=1500,seed=42):
    rng=np.random.default_rng(seed)
    groups=rng.integers(0,3,n)
    x=rng.normal(size=(n,5))+groups[:,None]*np.array([2,1,-2,1,2])
    y=rng.binomial(1,1/(1+np.exp(-x[:,0]+1)))
    z=StandardScaler().fit_transform(x)
    pca=PCA(n_components=2); coords=pca.fit_transform(z)
    labels=KMeans(n_clusters=3,n_init=10,random_state=seed).fit_predict(z)
    db=DBSCAN(eps=.8,min_samples=8).fit_predict(z)
    a,b,c,d=train_test_split(x,y,test_size=.25,random_state=seed,stratify=y)
    model=HistGradientBoostingClassifier(random_state=seed).fit(a,c)
    return {'silhouette':silhouette_score(z,labels),'davies_bouldin':davies_bouldin_score(z,labels),'roc_auc':roc_auc_score(d,model.predict_proba(b)[:,1]),'f1':f1_score(d,model.predict(b)),'pca_variance':float(pca.explained_variance_ratio_.sum())},pd.DataFrame({'pc1':coords[:,0],'pc2':coords[:,1],'cluster':labels,'dbscan':db})
