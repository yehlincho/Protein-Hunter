import alphafold3.cpp, sys, json, datetime, shutil
sys.path.insert(0,'/home/jupyter-yehlin/ProteinHunter')
from pathlib import Path
from alphafold3.data import pipeline, featurisation
from alphafold3.constants import chemical_components
from af3_ph.pipeline import Input
db=Path.home()/'alphafold3'/'alphafold3_data_save'
cfg=pipeline.DataPipelineConfig(
  jackhmmer_binary_path=shutil.which('jackhmmer'),nhmmer_binary_path=shutil.which('nhmmer'),
  hmmalign_binary_path=shutil.which('hmmalign'),hmmsearch_binary_path=shutil.which('hmmsearch'),
  hmmbuild_binary_path=shutil.which('hmmbuild'),small_bfd_database_path=str(db/'x'),
  mgnify_database_path=str(db/'x'),uniprot_cluster_annot_database_path=str(db/'x'),
  uniref90_database_path=str(db/'x'),ntrna_database_path=str(db/'x'),rfam_database_path=str(db/'x'),
  rna_central_database_path=str(db/'x'),pdb_database_path=str(db/'x'),seqres_database_path=str(db/'x'),
  jackhmmer_n_cpu=1,nhmmer_n_cpu=1,max_template_date=datetime.date.fromisoformat('2025-01-01'))
PDL1=('FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL'
      'KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK')
a3m=Path('/home/jupyter-yehlin/ProteinHunter/benchmark/msa/msas/A_env/msa.a3m').read_text()
for label,m in (('single',''),('colabfold',a3m)):
    js=json.dumps([{'name':'x','sequences':[{'protein':{'id':'A','sequence':PDL1,
        'unpairedMsa':m,'pairedMsa':'','templates':[]}}],
        'modelSeeds':[1],'dialect':'alphafold3','version':1}])
    fi=pipeline.DataPipeline(cfg).process(Input.from_json(js))
    ch=fi.chains[0]
    ex=featurisation.featurise_input(fold_input=fi,buckets=(256,),ccd=chemical_components.Ccd(),
        verbose=False,conformer_max_iterations=None,resolve_msa_overlaps=True)[0]
    print('CHECK', label, 'parsed_a3m_seqs=', ch.unpaired_msa.count('>'),
          'model_msa_feature_shape=', ex['msa'].shape, 'distinct_rows=', len(set(map(bytes, __import__('numpy').ascontiguousarray(ex['msa']).astype('uint8')))), flush=True)
