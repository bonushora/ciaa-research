# Reprodução / Reproduction

Use CPython 3.10.12 e a biblioteca padrão. Os comandos abaixo usam somente o laboratório e os dados sintéticos. Use CPython 3.10.12 and the standard library. The commands use only the laboratory and synthetic data.

```bash
set -e
set -o pipefail
sha256sum --check --strict MANIFEST.sha256
cd lab
python3 -B -m unittest discover -s tests -v
PYTHONHASHSEED=1 python3 -B -m src.lab evidence/vectors.json | cmp - evidence/experiments.json
PYTHONHASHSEED=2 python3 -B -m src.lab evidence/vectors.json | cmp - evidence/experiments.json
```

Esperado / Expected: 38 tests, 13 cases, 52 model runs, 222 prefix records.

Para reconstruir o caso externo, use o log como texto. Enumere as palavras FP16 finitas, compare o arredondamento a seis casas em cada posição e confirme a unicidade com decodificação racional independente. Some os candidatos em racionais e compare cada prefixo contra adições sequenciais em FP16 e em FP32 com saída FP16, com empate para par. Valores esperados: 16 posições unívocas, referência exata 109/16384 e acumulação FP16 simulada 0.00732421875.

To reconstruct the external case, read the log as text. Enumerate finite FP16 words, compare six-place rounding at each position and confirm uniqueness using independent rational decoding. Sum the selected candidates as rationals and check each prefix against sequential FP16 and FP32 addition with FP16 output and ties to even. Expected values: 16 unique positions, exact reference 109/16384 and simulated FP16 accumulation 0.00732421875.

[URLs e hashes / URLs and hashes](REFERENCES.json)
