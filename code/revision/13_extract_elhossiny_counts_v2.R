# Run from PancSpatial using the R installation previously used to read spatial.rds.
# Supports legacy Assay and standard Seurat v5 Assay5 count layers without SeuratObject.
args <- commandArgs(trailingOnly=TRUE)
project <- if(length(args)) args[[1]] else getwd()
rev <- file.path(project,'PDAC_lab_handoff','08_REVISION')
out <- file.path(rev,'inputs','Elhossiny','expression_panel_counts_v1.csv.gz')
if(file.exists(out)) stop('Output already exists: ',out)
if(!requireNamespace('Matrix',quietly=TRUE)) stop('Matrix package is required; use the existing R environment')
cv <- read.csv(file.path(rev,'results','panin_compositional_robustness_v1','region_coverage.csv'),stringsAsFactors=FALSE)
cv <- cv[cv$cohort=='Elhossiny discovery' & tolower(as.character(cv$eligible_10))=='true',]
stopifnot(nrow(cv)==4L, length(unique(cv$patient))==4L)
panels <- read.csv(file.path(rev,'results','bell_lesion_expression_v1','panel_coverage.csv'),stringsAsFactors=FALSE)
genes <- unique(unlist(strsplit(panels$used[tolower(as.character(panels$eligible))=='true'], ';',fixed=TRUE)))
meta <- read.csv(gzfile(file.path(rev,'inputs','Elhossiny','Elhossiny_spot_annotations.csv.gz')),stringsAsFactors=FALSE)
meta <- meta[meta$sample_Id %in% cv$sample_id,]
stopifnot(!anyDuplicated(meta$original_spot_id), all(meta$tissue=='Healthy'))
cat('Loading original spatial RDS\n'); flush.console()
obj <- readRDS(file.path(rev,'inputs','Elhossiny','spatial.rds'))
assays <- attr(obj,'assays'); cat('Assays:',names(assays),'\n')
if(!'Spatial' %in% names(assays)) stop('Spatial assay not present; inspect assay inventory')
a <- assays[['Spatial']]; cat('Spatial assay class:',class(a),'slots:',names(attributes(a)),'\n')
# Assay5 stores matrices separately from feature and cell membership maps.
# Read the stored matrix data and recover names in membership-map order.
map_names <- function(m, layer, what) {
  d <- attr(m,'dim'); dn <- attr(m,'dimnames')
  if (is.null(d) || is.null(dn)) {
    part <- tryCatch(methods::slot(m,'.Data'),error=function(e) NULL)
    if (!is.null(part)) { d <- dim(part); dn <- dimnames(part); m <- part }
  }
  if (length(d)!=2L || length(dn)!=2L || is.null(dn[[1]]) || is.null(dn[[2]]) || anyDuplicated(dn[[1]]) || anyDuplicated(dn[[2]]))
    stop('Invalid ',what,' membership map for ',layer)
  j <- match(layer,dn[[2]])
  if(is.na(j)) stop('Missing ',what,' membership for ',layer)
  v <- tryCatch(as.vector(m,mode='logical'),error=function(e) NULL)
  if(is.null(v) || length(v)!=prod(d)) {
    part <- tryCatch(methods::slot(m,'.Data'),error=function(e) NULL)
    v <- if(is.null(part)) NULL else as.vector(part,mode='logical')
  }
  if(is.null(v) || length(v)!=prod(d) || anyNA(v)) stop('Cannot decode ',what,' map; inspect serialized LogMap')
  dn[[1]][matrix(v,nrow=d[1],ncol=d[2])[,j]]
}
legacy <- attr(a,'counts')
if(!is.null(legacy) && length(dim(legacy))==2L && all(dim(legacy)>0L)) {
  layers <- list(counts=legacy); use_maps <- FALSE
} else {
  layers <- attr(a,'layers'); use_maps <- TRUE
  cat('Spatial layers:',paste(names(layers),collapse=', '),'\n')
  count_names <- grep('^counts($|[.])',names(layers),value=TRUE)
  if(!length(count_names)) stop('No raw counts layer found; normalized data will not be used')
  # Do not combine a joined counts matrix with split counts layers.
  if('counts' %in% count_names) count_names <- 'counts'
  layers <- layers[count_names]
}
results <- list(); seen <- character(); common_genes <- genes
for(nm in names(layers)) {
  x <- layers[[nm]]
  if(use_maps) {
    fn <- map_names(attr(a,'features'),nm,'feature')
    cn <- map_names(attr(a,'cells'),nm,'cell')
  } else { fn <- rownames(x); cn <- colnames(x) }
  if(is.null(fn) || is.null(cn) || anyNA(fn) || anyNA(cn) || anyDuplicated(fn) || anyDuplicated(cn)) stop('Invalid layer IDs: ',nm)
  if(!identical(as.integer(dim(x)),as.integer(c(length(fn),length(cn))))) stop('Layer dimensions do not match feature/cell maps: ',nm)
  # If matrix has retained names, require exact agreement with stored maps.
  if(!is.null(rownames(x)) && !identical(as.character(rownames(x)),as.character(fn))) stop('Feature names disagree with map: ',nm)
  if(!is.null(colnames(x)) && !identical(as.character(colnames(x)),as.character(cn))) stop('Cell names disagree with map: ',nm)
  ids <- meta$original_spot_id[meta$original_spot_id %in% cn]
  cat('Layer',nm,':',paste(dim(x),collapse=' x '),'; selected spots:',length(ids),'\n'); flush.console()
  if(!length(ids)) next
  if(any(ids %in% seen)) stop('Duplicate selected spot across count layers: ',nm)
  seen <- c(seen,ids)
  ix <- match(ids,cn); found <- intersect(genes,fn); common_genes <- intersect(common_genes,found)
  z <- x[,ix,drop=FALSE]
  values <- if(inherits(z,'sparseMatrix')) z@x else as.vector(z)
  if(!all(is.finite(values)) || !all(values>=0) || !all(abs(values-round(values))<1e-6)) stop('Layer is not nonnegative integer counts: ',nm)
  rm(values)
  depth <- Matrix::colSums(z); detected <- Matrix::colSums(z>0)
  if(any(depth<=0)) stop('Selected spots have zero counts: ',nm)
  small <- as.data.frame(t(as.matrix(z[match(found,fn),,drop=FALSE])),check.names=FALSE)
  names(small) <- found
  results[[nm]] <- data.frame(original_spot_id=ids,library_counts_retained_genes=as.numeric(depth),detected_retained_genes=as.numeric(detected),small,check.names=FALSE)
  rm(z,small); gc(verbose=FALSE)
}
if(!setequal(seen,meta$original_spot_id)) stop('Missing ',sum(!meta$original_spot_id %in% seen),' exact spot IDs; no fuzzy matching')
if(!length(common_genes)) stop('No common requested genes across selected count layers')
keep <- c('original_spot_id','library_counts_retained_genes','detected_retained_genes',common_genes)
res <- do.call(rbind,lapply(results,function(x) x[,keep,drop=FALSE]))
res <- res[match(meta$original_spot_id,res$original_spot_id),,drop=FALSE]
stopifnot(identical(as.character(res$original_spot_id),as.character(meta$original_spot_id)))
cat('Requested:',length(genes),'found:',length(common_genes),'\nMissing:',paste(setdiff(genes,common_genes),collapse=', '),'\n')
cat('Extracted:',dim(res),'\n')
a1 <- mean(res$library_counts_retained_genes==meta$nCount_Spatial)
a2 <- mean(res$detected_retained_genes==meta$nFeature_Spatial)
cat('Metadata count agreement:',a1,'\nMetadata gene agreement:',a2,'\n')
if(!isTRUE(a1==1 && a2==1)) warning('Metadata QC not exactly reproduced. Review discrepancies before interpreting downstream results.')
tmp <- paste0(out,'.tmp'); con <- gzfile(tmp,'wt'); write.csv(res,con,row.names=FALSE); close(con)
if(!file.rename(tmp,out)) stop('Failed to rename output')
cat('SUCCESS:',out,'\n')
