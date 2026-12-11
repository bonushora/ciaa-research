# Reconstrução e reprodução numérica independente de uma divergência de acumulação FP16 observada em GPU utilizando aritmética exata em CPU

**Thales Rangel** · [ORCID 0000-0002-0629-9731](https://orcid.org/0000-0002-0629-9731)

DOI: 10.5281/zenodo.25092592

## Resumo

Reconstruímos as 16 primeiras palavras FP16 de um caso de divergência de `cumsum` em GPU a partir dos decimais publicados e reproduzimos numericamente um valor observado. Dois procedimentos de enumeração identificaram uma palavra por posição. A soma racional é `109/16384` (`0.00665283203125`) e a simulação de acumulação sequencial FP16 produz `0.00732421875`, com erro relativo de `10.091743119266055%`. O resultado coincide à precisão publicada com o índice 15 de uma execução de 8.388.608 entradas. O estudo avalia compatibilidade aritmética. A execução física e o mecanismo do kernel permanecem em aberto.

## Palavras-chave

Ponto flutuante, FP16, soma cumulativa, aritmética exata, reprodução numérica, proveniência.

## Introdução

A adição de ponto flutuante depende da ordem de avaliação e do formato do acumulador. Uma discrepância entre CPU e GPU motiva a comparação com modelos explícitos. A pergunta deste estudo é se um prefixo reconstruído de forma unívoca permite reproduzir, na precisão do registro, um valor documentado por Khandelwal. A análise usa as evidências qualificadas da M01 e a revisão da M02.

## Trabalhos relacionados

IEEE 754 estabelece formatos e arredondamento. Higham analisa somas com diferentes ordens e métodos. Kahan e Ogita, Rump e Oishi oferecem antecedentes para soma compensada e transformações sem erro. Higham e Mary contextualizam a escolha de precisões distintas. Steele e White tratam conversão decimal recuperável sob outra regra de impressão. Neal exemplifica soma exata por superacumuladores. MPFR e SoftFloat oferecem referências de operações e arredondamento. ExBLAS e ReproBLAS tratam reduções reprodutíveis. FPBench padroniza a comparação, FPTaylor e Gappa tratam limites e provas, e Herbie procura reescritas. A revisão narrativa M02 verificou 18 fontes de anterioridade e 20 referências ao incluir o contexto PyTorch e o artefato de Khandelwal.

## Fundamentação matemática

Sejam `xᵢ` as fontes exatas, `qᵢ` as entradas quantizadas, `aᵢ` os operandos convertidos ao acumulador, `z` o estado acumulado e `y` a saída convertida. Para valores finitos, o erro se decompõe em quatro parcelas.

```text
y − Σx = (Σq − Σx) + (Σa − Σq) + (z − Σa) + (y − z)
m = max(0, n − 1)
γₘ = mu / (1 − mu)
|z − Σa| ≤ γₘ Σ|aᵢ|
```

O limite sequencial exige `mu < 1`, operandos finitos e cada adição exata local igual a zero ou em faixa normal finita, com `u` igual à unidade de arredondamento do acumulador. A conversão final é avaliada separadamente, incluindo o regime subnormal quando aplicável.

## Metodologia

A M01 enumerou as 65.536 palavras FP16, excluiu 2.048 padrões não finitos e comparou as 63.488 palavras finitas com os decimais publicados, de acordo com `round(v, 6)`. Um procedimento usou `struct` e o outro decodificação racional e arredondamento exato a milionésimos. Os conjuntos de candidatos coincidiram nas 16 posições. Os experimentos de soma arredondaram para o mais próximo, com empate para par. A primeira entrada convertida inicializou a acumulação. Cada adição posterior arredondou no formato do acumulador e cada saída de prefixo foi convertida sem realimentação. A M01 conferiu os 16 prefixos de ambos os modelos por conversões independentes com `struct` e verificou a exatidão de cada soma intermediária em binary64 antes do arredondamento. O vínculo documental compara os bytes das capturas anteriores com os dois arquivos fixados no commit.

## Ambiente experimental

O laboratório M01 registrou CPython 3.10.12, Linux 6.8.0-65-generic x86_64 e AMD Ryzen 5 5600GT. As duas sementes de hash produziram JSON idêntico byte a byte no ambiente registrado. O registro externo informa PyTorch 2.8.0+cu129 e NVIDIA L40S. A M03 verificou os artefatos por leitura e comparações documentais.

## Resultados

O laboratório registrou 38 testes aprovados, 13 casos sintéticos, 52 execuções de modelos e 222 registros de somatórios parciais, incluindo prefixos vazios, em quatro formatos: FP16, BF16, FP32 e FP64. O caso externo foi analisado separadamente. Cada uma das 16 posições apresentou um candidato FP16 e houve zero ambiguidades.

```text
EXACT_REFERENCE=109/16384
EXACT_DECIMAL=0.00665283203125
SIMULATED_FP16=0.00732421875
ABSOLUTE_ERROR=11/16384
RELATIVE_ERROR_PERCENT=10.091743119266055
```

O erro relativo percentual é `100 × 11/109`. A acumulação FP32 com saída FP16 produz `0.00665283203125`. O log mostra no índice 15 `0.00665283` para a referência e CPU e `0.00732422` para a GPU, na execução de 8.388.608 entradas. Para `n=16` isolado, informa contagens de divergências, incluindo 12 diferenças FP16 a partir do índice 4, e zero na comparação com a variante que solicita FP32.

## Discussão

A acumulação sequencial FP16 explica matematicamente o valor publicado dentro da precisão de impressão. No prefixo reconstruído, seu resultado fica fora do limite composto do modelo sequencial FP32 com saída FP16, sob as hipóteses avaliadas. Isso sustenta incompatibilidade com esse modelo específico. A igualdade do valor impresso não identifica o algoritmo, a precisão efetiva ou o caminho de despacho do kernel. Os resultados complementam o trabalho de Khandelwal e preservam a contribuição experimental original.

## Ameaças à validade

A reconstrução depende da regra decimal observada e da interpretação das 16 posições como palavras FP16. A concordância dos métodos reduz o risco de erro no decodificador, embora ambos usem o mesmo registro. A impressão com oito casas limita a discriminação entre modelos. A correspondência de bytes comprova identidade documental. O log continua sendo evidência indireta da execução física. Um backend, um prefixo e uma revisão narrativa limitam a generalização.

## Limitações

O estudo cobre adição e conversão no domínio qualificado e a reprodução por simulação de um prefixo FP16. O vetor integral, a reprodução de BF16, reduções paralelas, modos alternativos de arredondamento e a reprodução física em GPU ficam fora do escopo demonstrado. A precisão efetiva do kernel permanece indeterminada. GPUs continuam necessárias quando a pergunta exige observar o comportamento físico ou a implementação no dispositivo. A originalidade científica permanece por estabelecer.

## Disponibilidade de código e dados

O pacote candidato inclui o laboratório em CPU, vetores sintéticos e instruções de reprodução. As fontes externas podem ser consultadas pelas URLs fixadas abaixo. O vetor integral da execução em GPU está fora do material analisado.

- [cumsum_check.py](https://raw.githubusercontent.com/tech4biz-yasha/ai-chip-integrity/0ce195bad1be8dd3106a84156c415e8313054c37/results/evidence/cumsum_check.py) · SHA-256 `7a17e54a1a45f4b78dfd15da077ba8ea98dd1cdd65e011a387ae0db08814b3a3`
- [l40s_cumsum_check.txt](https://raw.githubusercontent.com/tech4biz-yasha/ai-chip-integrity/0ce195bad1be8dd3106a84156c415e8313054c37/results/evidence/l40s_cumsum_check.txt) · SHA-256 `dc8eb1a751c0d83aaec94abdcfb7c7d565351bc938626c7a298cc10de0156ca4`

[Reprodução / Reproduction](REPRODUCTION.md) · [Referências / References](REFERENCES.json)

## Conclusão

Duas reconstruções concordantes e uma conferência aritmética independente sustentam a reprodução numérica em CPU de um resultado documentado em GPU no recorte analisado. O resultado estabelece compatibilidade com um modelo sequencial FP16. Validação física e atribuição causal permanecem questões distintas.

## Agradecimentos e atribuições

Reconhecemos Yasha Khandelwal pela contribuição original de observar e documentar a divergência de `cumsum` em GPU e publicar o script, o log e os valores de entrada. O caso usa [ai-chip-integrity](https://github.com/tech4biz-yasha/ai-chip-integrity) no commit `0ce195bad1be8dd3106a84156c415e8313054c37`. O crédito é atribuído à evidência experimental de origem.

## Referências

- IEEE. *IEEE Standard for Floating-Point Arithmetic*. 2019 · 754-2019. [IEEE](https://standards.ieee.org/ieee/754/6210/)
- Nicholas J. Higham. *The Accuracy of Floating Point Summation*. 1993 · DOI 10.1137/0914050. [HIGHAM](https://epubs.siam.org/doi/10.1137/0914050)
- William Kahan. *Further Remarks on Reducing Truncation Errors*. 1965 · DOI 10.1145/363707.363723. [KAHAN](https://convexoptimization.com/TOOLS/Kahan.pdf)
- Takeshi Ogita, Siegfried M. Rump, Shin’ichi Oishi. *Accurate Sum and Dot Product*. 2005 · DOI 10.1137/030601818. [OGITA](https://ogilab.w.waseda.jp/ogita/math/doc/2005_OgRuOi.pdf)
- Nicholas J. Higham, Theo Mary. *Mixed precision algorithms in numerical linear algebra*. 2022 · DOI 10.1017/S0962492922000022. [MIXED](https://www.cambridge.org/core/journals/acta-numerica/article/mixed-precision-algorithms-in-numerical-linear-algebra/43CA701BA29251B5790C653E66F46197)
- Guy L. Steele Jr., Jon L. White. *How to print floating-point numbers accurately*. 2004 · DOI 10.1145/989393.989431. [STEELE](https://doi.org/10.1145/989393.989431)
- Radford M. Neal. *Fast exact summation using small and large superaccumulators*. 2015. [NEAL](https://arxiv.org/abs/1505.05571)
- GNU MPFR project. *GNU MPFR manual*. 4.2.2. [MPFR](https://www.mpfr.org/mpfr-current/mpfr.html)
- John R. Hauser. *Berkeley SoftFloat Release 3e: Library Interface*. 2018-01-20 · 3e. [SOFTFLOAT](https://www.jhauser.us/arithmetic/SoftFloat-3/doc/SoftFloat.html)
- ExBLAS project. *ExBLAS — Exact (fast, accurate, and reproducible) BLAS library*. 1.0. [EXBLAS](https://github.com/riakymch/exblas)
- Sylvain Collange, David Defour, Stef Graillat, Roman Iakymchuk. *Numerical reproducibility for the parallel reduction on multi- and many-core architectures*. 2015 · DOI 10.1016/j.parco.2015.09.001. [PARALLEL](https://perso.lip6.fr/Stef.Graillat/papers/parco2015.pdf)
- James Demmel, Willow Ahrens, Hong Diep Nguyen. *Efficient Reproducible Floating Point Summation and BLAS*. 2016 · UCB/EECS-2016-121. [REPROBLAS](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-121.html)
- Nasrine Damouche, Matthieu Martel, Pavel Panchekha, Chen Qiu, Alex Sanchez-Stern, Zachary Tatlock. *Toward a Standard Benchmark Format and Suite for Floating-Point Analysis*. 2016. [FPBENCH](https://fptalks.org/nsv16-paper.pdf)
- Alexey Solovyev, Marek Baranowski, Ian Briggs, Charles Jacobsen, Zvonimir Rakamaric, Ganesh Gopalakrishnan. *Rigorous Estimation of Floating-Point Round-off Errors with Symbolic Taylor Expansions*. 2018 · DOI 10.1145/3230733. [FPTAYLOR](https://soarlab.org/publications/2018_toplas_sbbjrg/)
- Guillaume Melquiond. *Gappa User’s Guide*. [GAPPA](https://gappa.gitlabpages.inria.fr/gappa/)
- Pavel Panchekha, Alex Sanchez-Stern, James R. Wilcox, Zachary Tatlock. *Automatically Improving Accuracy for Floating Point Expressions*. 2015. [HERBIE](https://homes.cs.washington.edu/~ztatlock/599z-17sp/papers/herbie-panchekha-pldi15.pdf)
- Anwar Hossain Zahid, Ignacio Laguna, Wei Le. *Testing GPU Numerics: Finding Numerical Differences Between NVIDIA and AMD GPUs*. 2024-10-11 · arXiv v1 · DOI 10.48550/arXiv.2410.09172. [VARITY](https://arxiv.org/abs/2410.09172)
- John R. Hauser. *Berkeley TestFloat*. [TESTFLOAT](https://www.jhauser.us/arithmetic/TestFloat.html)
- PyTorch project. *Numerical accuracy*. 2.8. [PYTORCH](https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html)
- Yasha Khandelwal. *ai-chip-integrity*. `0ce195bad1be8dd3106a84156c415e8313054c37`. [cumsum_check.py](https://raw.githubusercontent.com/tech4biz-yasha/ai-chip-integrity/0ce195bad1be8dd3106a84156c415e8313054c37/results/evidence/cumsum_check.py) · [l40s_cumsum_check.txt](https://raw.githubusercontent.com/tech4biz-yasha/ai-chip-integrity/0ce195bad1be8dd3106a84156c415e8313054c37/results/evidence/l40s_cumsum_check.txt)
