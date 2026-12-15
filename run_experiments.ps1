# Requirement G experiments. Run from the repo root AFTER `make_eval_queries.py merge` succeeded:
#   powershell -ExecutionPolicy Bypass -File run_experiments.ps1 *> eval\experiments_log.txt
# Takes roughly 1 hour on CPU (embedding the alternative chunkings / model is the slow part).
# Each step writes eval\retrieval_results_<tag>.json - these are the numbers for the report.
$ErrorActionPreference = "Continue"
py src\eval\evaluate_retrieval.py --tag base                                   # main config, all strategies + ablations
py src\eval\evaluate_retrieval.py --index hnsw --tag hnsw --strategies dense auto   # exact vs approximate index
py src\eval\evaluate_retrieval.py --model sentence-transformers/all-MiniLM-L6-v2 --tag minilm --strategies dense hybrid auto
py src\ingest\parse_and_chunk.py build --chunk-size 100 --overlap 20 --out data\processed_c100
py src\eval\evaluate_retrieval.py --out data\processed_c100 --tag chunk100 --strategies dense hybrid auto
py src\ingest\parse_and_chunk.py build --chunk-size 400 --overlap 80 --out data\processed_c400
py src\eval\evaluate_retrieval.py --out data\processed_c400 --tag chunk400 --strategies dense hybrid auto
