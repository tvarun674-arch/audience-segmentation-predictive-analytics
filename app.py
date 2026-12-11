import streamlit as st
from model import run

st.set_page_config(page_title="Audience Intelligence",layout="wide")
st.title("Audience Segmentation & Predictive Analytics")
st.caption("Synthetic audience research prototype")
n=st.slider("Audience sample size",500,5000,1500,500)
seed=st.number_input("Random seed",min_value=0,max_value=100000,value=42)
if st.button("Run analysis"):
    with st.spinner("Training models and evaluating segments..."):
        st.session_state.results=run(n=n,seed=int(seed))
if "results" in st.session_state:
    metrics,table=st.session_state.results
    for col,(key,label) in zip(st.columns(5),[("silhouette","Silhouette"),("davies_bouldin","Davies–Bouldin"),("roc_auc","ROC-AUC"),("f1","F1 score"),("pca_variance","PCA variance")]):
        col.metric(label,f"{metrics[key]:.3f}")
    method=st.radio("Clustering method",["K-Means","DBSCAN"],horizontal=True)
    key="cluster" if method=="K-Means" else "dbscan"
    plot=table.assign(segment=table[key].astype(str))
    st.scatter_chart(plot,x="pc1",y="pc2",color="segment")
    st.subheader("Segment distribution")
    st.bar_chart(plot.groupby("segment").size().rename("Audience count"))
    st.caption("DBSCAN label -1 represents noise. PCA axes are standardized feature projections, not original behavioral units.")
    st.dataframe(table)
    st.download_button("Download audience segments",table.to_csv(index=False),"audience_segments.csv","text/csv")
    st.info("Classification scores use a held-out synthetic test set. Clustering scores describe K-Means on the full sample.")
