#!/usr/bin/env Rscript
# Three-section annotation pilot. No lesion assignments or regional comparisons.
Sys.setenv(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(mixtools); library(ggplot2)})
options(Seurat.object.assay.version='v3')
future::plan(future::sequential)
set.seed(123)
args <- commandArgs(trailingOnly=TRUE)
root <- if(length(args)>=1) args[1] else 'PDAC_lab_handoff/08_REVISION/inputs/Xenium/extracted'
out <- if(length(args)>=2) args[2] else 'PDAC_lab_handoff/08_REVISION/results/xenium_sct_annotation_v1'
samples <- if(length(args)>2) args[3:length(args)] else c('PanIN1132','PanIN1134','PanIN1144')
stopifnot(length(samples)>=2, !anyDuplicated(samples))
if(dir.exists(out) && file.exists(file.path(out,'SUCCESS.txt'))) stop('Output already completed; choose another output directory')
dir.create(out, recursive=TRUE, showWarnings=FALSE)
writeLines(capture.output(sessionInfo()),file.path(out,'session_info.txt'))
writeLines(c('Pilot annotation; no pathology labels or final fibroblast identities.', 'Original raw section names retained; sample corrections not applied.', 'SCT v2 per section; merge; 30 PCs, resolution 1.', 'Mixture thresholds and coexpression are candidate evidence, not validated cell types.', 'No outcome-based threshold selection.'), file.path(out,'analysis_scope.txt'))
panels <- list(author=c('FAP','LUM','DCN','COL1A1'), broad=c('DCN','LUM','COL1A1','COL1A2','PDGFRA'), epithelial=c('EPCAM','KRT7','KRT8','CDH1'), immune=c('PTPRC','CD3D','CD79A','LYZ'), endothelial=c('PECAM1','VWF','KDR','CLEC14A'), mural=c('MYH11','KCNJ8','PDGFRB','ACTG2'), panin_program=c('MUC5AC','TFF1','TFF2','CEACAM6'))
read_section <- function(s) {
  d <- file.path(root,s); m <- file.path(d,'cell_feature_matrix')
  files <- file.path(m,c('features.tsv.gz','barcodes.tsv.gz','matrix.mtx.gz'))
  stopifnot(all(file.exists(c(files,file.path(d,'cells.csv.gz')))))
  f <- read.delim(gzfile(files[1]),header=FALSE,stringsAsFactors=FALSE,quote='',comment.char='')
  b <- read.delim(gzfile(files[2]),header=FALSE,stringsAsFactors=FALSE,quote='',comment.char='')[[1]]
  x <- as(readMM(gzfile(files[3])), 'CsparseMatrix')
  stopifnot(nrow(f)==nrow(x),length(b)==ncol(x),!anyDuplicated(b),ncol(f)>=3, all(is.finite(x@x)), all(x@x>=0), all(x@x==round(x@x)))
  keep <- f[[3]]=='Gene Expression'; x <- x[keep,,drop=FALSE]; rownames(x)<-f[[2]][keep]; colnames(x)<-b
  stopifnot(!anyDuplicated(rownames(x)))
  md <- read.csv(gzfile(file.path(d,'cells.csv.gz')),stringsAsFactors=FALSE,check.names=FALSE)
  stopifnot(all(c('cell_id','x_centroid','y_centroid','transcript_counts','cell_area','nucleus_area') %in% names(md)),!anyDuplicated(md$cell_id),setequal(b,md$cell_id))
  md <- md[match(b,md$cell_id),,drop=FALSE]; stopifnot(identical(as.character(md$cell_id),as.character(b)),all(Matrix::colSums(x)==md$transcript_counts),all(is.finite(md$x_centroid)),all(is.finite(md$y_centroid)),all(is.finite(md$cell_area)&md$cell_area>0),all(is.finite(md$nucleus_area)&md$nucleus_area>0))
  nonempty <- Matrix::colSums(x)>0
  qc <- data.frame(raw_section=s,n_total=length(b),n_nonempty=sum(nonempty),n_empty=sum(!nonempty),n_genes=nrow(x),median_transcripts=median(Matrix::colSums(x)),median_genes=median(Matrix::colSums(x>0)))
  x <- x[,nonempty,drop=FALSE]; md <- md[nonempty,,drop=FALSE]; md$raw_section <- s
  md$unique_id <- paste(s,md$cell_id,sep='__'); rownames(md)<-md$unique_id; colnames(x)<-md$unique_id
  for(p in names(panels)) {
    g <- intersect(panels[[p]],rownames(x)); if(length(g)<2) stop('Insufficient markers for ',p,' in ',s)
    md[[paste0(p,'_n_detected')]] <- Matrix::colSums(x[g,,drop=FALSE]>0)
    md[[paste0(p,'_raw_sum')]] <- Matrix::colSums(x[g,,drop=FALSE])
  }
  for(g in unique(c(unlist(panels),'FAP','ACTA2','POSTN','TAGLN'))) if(g %in% rownames(x)) md[[paste0('raw_',g)]]<-as.numeric(x[g,])
  stopifnot('raw_PTPRC' %in% names(md))
  list(x=x,md=md,qc=qc)
}
objs <- list(); qcs <- list(); features <- NULL
for(s in samples){
  message('Loading ',s); z<-read_section(s); qcs[[s]]<-z$qc
  if(is.null(features)) features<-sort(rownames(z$x)) else if(!identical(features,sort(rownames(z$x)))) stop('Gene panel differs between sections: ',s)
  o <- CreateSeuratObject(counts=z$x,assay='Xenium',project=s,meta.data=z$md,min.cells=0,min.features=0)
  rm(z); gc()
  message('SCTransform ',s); o<-SCTransform(o,assay='Xenium',new.assay.name='SCT',vst.flavor='v2',clip.range=c(-10,10),return.only.var.genes=FALSE,seed.use=123,verbose=TRUE)
  objs[[s]]<-o; rm(o); gc()
}
write.csv(do.call(rbind,qcs),file.path(out,'section_qc.csv'),row.names=FALSE)
message('Merging sections'); o<-merge(objs[[1]],y=objs[-1],merge.data=TRUE); rm(objs); gc(); DefaultAssay(o)<-'SCT'
resid <- GetAssayData(o,assay='SCT',layer='scale.data'); feats <- rownames(resid); rm(resid)
if(length(feats)<31) stop('Too few common SCT residual features')
o<-RunPCA(o,assay='SCT',features=feats,npcs=30,seed.use=123,verbose=FALSE)
o<-FindNeighbors(o,reduction='pca',dims=1:30,verbose=FALSE)
o<-FindClusters(o,resolution=1,random.seed=123,verbose=FALSE)
# Reproduce author scoring parameters where possible; report any reduced control pool.
scoregenes<-intersect(panels$author,rownames(o[['SCT']]))
stopifnot(length(scoregenes)==4)
ctrl_used<-15L
scored <- tryCatch(AddModuleScore(o,features=list(scoregenes),nbin=24,ctrl=15,seed=123,name='author_score',assay='SCT',search=FALSE), error=function(e) {message('Author scoring failed: ',conditionMessage(e)); NULL})
if(is.null(scored)) {ctrl_used<-10L; scored<-AddModuleScore(o,features=list(scoregenes),nbin=24,ctrl=10,seed=123,name='author_score',assay='SCT',search=FALSE)}
o<-scored; rm(scored); gc()
md<-o[[]]; stopifnot(all(is.finite(md$author_score1)))
# Mixture component numbering is arbitrary. Preserve the authors' literal index and the highest-mean component rule separately.
set.seed(123)
fit<-tryCatch(normalmixEM(md$author_score1,k=3,maxit=1000,maxrestarts=10,verb=FALSE),error=function(e){message('Mixture fit failed: ',conditionMessage(e));NULL})
md$author_candidate_literal<-NA; md$author_candidate_highmean<-NA
if(!is.null(fit) && length(fit$mu)==3 && all(is.finite(c(fit$mu,fit$sigma,fit$lambda))) && all(fit$sigma>0)) {
  hi<-which.max(fit$mu); th1<-fit$mu[1]-fit$sigma[1]; thhi<-fit$mu[hi]-fit$sigma[hi]
  # Nonconverged fits are not used for candidate calls.
  ll<-fit$all.loglik; converged<-length(ll)>=2 && is.finite(tail(ll,1)-tail(ll,2)[1]) && abs(diff(tail(ll,2)))<1e-6
  write.csv(data.frame(component=1:3,mean=fit$mu,sd=fit$sigma,weight=fit$lambda,highest_mean=1:3==hi,ctrl=ctrl_used,converged=converged),file.path(out,'author_score_mixture.csv'),row.names=FALSE)
  # Authors use SCT PTPRC >0; raw PTPRC separately retained.
  sctpt<-as.numeric(GetAssayData(o,assay='SCT',layer='data')['PTPRC',rownames(md)])
  md$SCT_PTPRC<-sctpt
  if(converged){md$author_candidate_literal<-md$author_score1>th1 & sctpt==0;md$author_candidate_highmean<-md$author_score1>thhi & sctpt==0}
  write.csv(data.frame(rule=c('literal_component_1','highest_mean_component'),threshold=c(th1,thhi),converged=converged),file.path(out,'candidate_thresholds.csv'),row.names=FALSE)
} else writeLines('Mixture unavailable; continuous scores retained, no mixture calls made.',file.path(out,'mixture_warning.txt'))
md$epithelial_flag<-md$epithelial_n_detected>=2
md$endothelial_flag<-md$endothelial_n_detected>=2
md$mural_flag<-md$mural_n_detected>=2
md$broad_candidate<-md$broad_n_detected>=2 & md$raw_PTPRC==0 & !md$epithelial_flag & !md$endothelial_flag
# Preserve mural overlap explicitly rather than silently labeling all mural cells fibroblasts.
md$cluster<-as.character(o$seurat_clusters)
con<-gzfile(file.path(out,'cell_annotation_evidence.csv.gz'),'wt'); write.csv(md,con,row.names=FALSE); close(con)
# Cluster marker detection rates and mean raw counts; no hard-coded source cluster labels.
groups<-split(seq_len(nrow(md)),md$cluster)
marker_cols<-grep('^raw_',names(md),value=TRUE); marker_cols<-setdiff(marker_cols,'raw_section')
rows<-lapply(names(groups),function(k){ii<-groups[[k]]; do.call(rbind,lapply(marker_cols,function(g) data.frame(cluster=k,n_cells=length(ii),gene=sub('^raw_','',g),fraction_detected=mean(md[ii,g]>0),mean_raw=mean(md[ii,g]))))})
write.csv(do.call(rbind,rows),file.path(out,'cluster_marker_evidence.csv'),row.names=FALSE)
summary_cols<-c('author_candidate_literal','author_candidate_highmean','broad_candidate','epithelial_flag','endothelial_flag','mural_flag')
summary_one<-function(ii){ d<-data.frame(n_cells=length(ii),median_author_score=median(md$author_score1[ii])); for(k in summary_cols) d[[paste0(k,'_fraction')]]<-if(all(is.na(md[ii,k]))) NA_real_ else mean(md[ii,k],na.rm=TRUE); d }
summary_by<-function(g){do.call(rbind,lapply(split(seq_len(nrow(md)),g),summary_one))}
a<-summary_by(md$raw_section);a$raw_section<-rownames(a);write.csv(a,file.path(out,'section_annotation_summary.csv'),row.names=FALSE)
a<-summary_by(md$cluster);a$cluster<-rownames(a);write.csv(a,file.path(out,'cluster_annotation_summary.csv'),row.names=FALSE)
for(s in samples){ d<-md[md$raw_section==s,]; p<-ggplot(d,aes(x=x_centroid,y=y_centroid,color=cluster))+geom_point(size=.16)+scale_y_reverse()+coord_equal()+theme_bw()+labs(title=paste(s,'new cluster labels'),x='X (um)',y='Y (um)');ggsave(file.path(out,paste0(s,'_clusters.png')),p,width=9,height=8,dpi=160)
  for(v in c('author_score1','broad_candidate','epithelial_flag','author_candidate_highmean')){if(all(is.na(d[[v]]))) next;p<-ggplot(d,aes(x=x_centroid,y=y_centroid,color=.data[[v]]))+geom_point(size=.16)+scale_y_reverse()+coord_equal()+theme_bw()+labs(title=paste(s,v,'(pilot)'),x='X (um)',y='Y (um)');ggsave(file.path(out,paste0(s,'_',v,'.png')),p,width=8,height=8,dpi=160)}
}
# Save the merged object with candidate evidence; original files are never changed.
for(v in c('author_candidate_literal','author_candidate_highmean','broad_candidate','epithelial_flag','endothelial_flag','mural_flag')) o[[v]]<-setNames(md[[v]],rownames(md))
saveRDS(o,file.path(out,'xenium_sct_pilot.rds'),compress=FALSE)
print(do.call(rbind,qcs)); print(read.csv(file.path(out,'section_annotation_summary.csv')))
writeLines(c('SUCCESS',paste('Sections:',paste(samples,collapse=', ')),paste('Module score ctrl:',ctrl_used)),file.path(out,'SUCCESS.txt'))
message('SUCCESS: ',out)
