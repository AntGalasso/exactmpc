# ExactMPC: Zero-Trust Active-Set Detection & KKT Certification for Parametric Quadratic Programming

**ExactMPC** è un framework per l'accelerazione della risoluzione di problemi di **Programmazione Quadratica Parametrica (pQP)** nel **Model Predictive Control (MPC)** tramite rilevamento neurale dell'insieme attivo (*active-set detection*) accoppiato a una **certificazione KKT esatta a posteriori** (*Zero-Trust*) e a un **fallback deterministico** verso risolutori QP classici.

L'idea centrale nasce da una constatazione pratica nel controllo numerico in tempo reale:
- I risolutori QP standard (come OSQP, DAQP, Clarabel o algoritmi di *active-set*/*interior-point*) dedicano gran parte del tempo computazionale all'identificazione combinatoria del sottoinsieme di vincoli attivi $\mathcal{W}^*(\theta)$ al punto ottimo.
- Una rete neurale addestrata a predire direttamente il controllo $u^*(\theta)$ o l'insieme attivo $\mathcal{W}^*(\theta)$ può essere molto rapida in inferenza, ma **non offre garanzie formali** su ammissibilità primale/duale o ottimalità globale, soprattutto fuori distribuzione o ad alta dimensionalità.
- **ExactMPC** adotta un approccio **Zero-Trust**: il modello neurale propone un fascio ordinato di candidati combinatori (**Top-$K$**), ma **nessuna predizione viene accettata sulla fiducia**. Ogni candidato viene verificato tramite condizioni **KKT** rigorose; se nessun candidato supera la certificazione, il sistema ripiega su un risolutore esatto.

---

## 1. Architettura Concettuale e Pipeline Zero-Trust

A ogni passo di controllo, dato il parametro di stato $\theta$, si considera il problema QP parametrico:

$$\min_{u} \; \frac{1}{2} u^T P u + q(\theta)^T u \quad \text{s.t.} \quad G u \le h(\theta)$$

dove:
- $P \succeq 0$ è la matrice del costo quadratico,
- $q(\theta)$ e $h(\theta)$ dipendono dal parametro $\theta$,
- $\kappa$ indica il numero di vincoli considerati nel problema / nella rappresentazione del rilevatore.

### Flusso di esecuzione in 4 fasi
1. **Costruzione delle feature dei vincoli (`ConstraintFeatureBuilder`):** a partire dall'istanza $(P, G)$ e dai vettori $(q(\theta), h(\theta))$, vengono costruite le feature per ciascun vincolo.
2. **Predizione dei logit e generazione del fascio Top-$K$:** una rete neurale (`resnet`, `transformer` o `ssm`) produce un logit per ciascun vincolo. Da tali punteggi vengono estratti fino a $K$ candidati di insieme attivo (`topk`, nell'attuale sweep `topk=8`).
3. **Certificazione KKT esatta:** il certificatore verifica per i candidati l'ammissibilità primale, la non-negatività dei moltiplicatori duali associati ai vincoli attivi e le condizioni di stazionarietà/complementarità KKT entro tolleranze numeriche strette.
4. **Fallback deterministico:** se un candidato è certificato come ottimo globale, viene restituito con subottimalità a livello di precisione di macchina ($\sim 10^{-13}\text{–}10^{-11}$). In caso contrario (`zt_fallback_rate`), il controllo passa al risolutore esatto di riferimento, preservando la sicurezza e l'ottimalità.

---

## 2. Evoluzione Sperimentale e Ottimizzazioni Sistemistiche (2× Tesla T4)

Durante la campagna sperimentale su **Kaggle (2× NVIDIA Tesla T4)** sono emersi e stati risolti diversi colli di bottiglia critici sia a livello di **throughput computazionale** sia di **stabilità dell'addestramento** e **aggregazione dei risultati**.

### 2.1 Dalla lettura da disco alla RAM Feature Cache (`FeatureDataset`)
- **Problema iniziale:** `FeatureDataset.__getitem__` leggeva i campioni dagli shard su disco e ricalcolava le feature tramite `ConstraintFeatureBuilder.build(...)` a ogni epoca su un singolo thread (`num_workers=0`), tenendo la GPU sottoutilizzata e portando la durata di un'epoca intorno ai **25–40 secondi**.
- **Soluzione:** pre-caricamento degli split (`train` e `val`) in **RAM** con salvataggio in cache tensoriale su disco (`_feat_cache_<split>_<n>.pt`) e `pin_memory=True` quando CUDA è disponibile.
- **Impatto:** i tempi per epoca su $\kappa=20$ e $\kappa=100$ sono scesi a **`0.6–3.0 s`** (fino a $\sim 30\times$ più veloci rispetto alle fasi iniziali lente), rendendo praticabile un'esplorazione ampia su più architetture e scale.

### 2.2 Precisione mista (`fp16` + `GradScaler`) e isolamento multi-GPU
- Le schede **Tesla T4** non dispongono del supporto nativo `bf16` come architetture più recenti, per cui i run sono stati configurati su **`fp16`** con `torch.amp.GradScaler("cuda", enabled=...)` per mantenere stabile l'aggiornamento dei gradienti in mixed precision.
- Per sfruttare entrambe le T4 senza collisioni di porte o contese sulle risorse, lo sweep è stato suddiviso in due script paralleli (`CUDA_VISIBLE_DEVICES=0` e `CUDA_VISIBLE_DEVICES=1`) con `torch.distributed.run --standalone`.

### 2.3 Hard-Negative Mining (DAgger) e ripristino del miglior checkpoint (`best_state`)
- **Problema riscontrato nei primi test di mining:** concatenare l'intero buffer di *hard negatives* a ogni mini-batch faceva crescere la dimensione effettiva del batch (fino a rallentamenti di decine di secondi per epoca e rischio OOM), oltre a impostare valori fittizi di `slack` e `nu` che potevano degradare il `val_f1` verso `0.0000` nelle epoche finali. Inoltre, la valutazione Zero-Trust finale veniva eseguita sull'ultimo stato del modello anziché su quello con `best_val_f1`.
- **Soluzione:**
  - limitazione del buffer di *hard negatives* a un massimo di **512** campioni;
  - *subsampling* controllato per batch (fino a `1/8` della dimensione del batch, minimo 4);
  - salvataggio in memoria del `best_state` corrispondente al massimo `val_f1` e ripristino di tali pesi prima di `evaluate_zero_trust`.

### 2.4 Correzione del device in `detector.py` e robustezza del CSV di sweep
- In `detector.py`, l'input `x` viene esplicitamente allineato a `device` e `dtype` dei parametri del modello (`_p0 = next(model.parameters())`) e riportato su CPU per la valutazione/certificazione.
- In `run_gpu_sweep.py`, la scrittura di `sweep_summary.csv` è stata resa robusta all'unione delle chiavi (`all_fields` con `extrasaction="ignore"`), evitando che un singolo run fallito (ad esempio per OOM) facesse fallire la serializzazione del riepilogo dei run completati.

---

## 3. Storico dei Risultati Precedenti e Progressione delle Metriche

Prima dello sweep completo a 31 run su 2× T4, le prove preliminari e le sonde di scala avevano già evidenziato alcune tendenze fondamentali:

- **Baseline iniziale su CPU:** tasso di fallback elevato (**88%–100%**), `Top-K hit rate` intorno all'**11.6%** e latenze `p50` nell'ordine di **5.0–10.0 ms**.
- **Smoke test su GPU (`ResNet 1M`, $\kappa=20$, 10 epoche):** `zt_fallback_rate` sceso al **69.5%**, `zt_topk_hit_rate` salito al **30.5%**, latenza `p50` a **2.63 ms** e massima subottimalità KKT pari a **`2.37e-13`**.
- **Run esteso su GPU (`ResNet 100K`, $\kappa=20$, 30 epoche):** `zt_topk_hit_rate` al **35.2%**, `zt_fallback_rate` al **64.8%** e latenza `p50` a **2.02 ms**.
- **Sonda ad alta dimensionalità ($\kappa=5000$, $n=60$, orizzonte $320$, 256 QP certificati):** generazione del dataset in **6.6 s**, subottimalità KKT confermata su scala **`4.31e-12`** e latenza del solver di riferimento intorno a **45.8 ms**.

---

## 4. Sweep H8 (Scaling Laws): Analisi dei 29 Run Completati

Lo sweep **H8** è stato progettato per studiare la scalabilità del rilevatore attivo lungo quattro dimensioni:
1. **Numero di vincoli ($\kappa$):** `20`, `100`, `500`, `2000`, `5000`
2. **Architettura:** `resnet`, `transformer`, `ssm`
3. **Scala dei parametri:** `100K`, `1M`, `10M`
4. **Dimensione del dataset:** `2048`, `8192`, `16384` (ridotta a `4096` per $\kappa=5000$)

Su **31 run pianificati**, **29 run sono stati completati** e salvati con `summary.csv`. I restanti 2 run su $\kappa=5000$ non sono stati completati perché `xxl-k5000-resnet-10M-n4096` ha incontrato un errore **CUDA Out of Memory** (`Tried to allocate 978.00 MiB`) e lo script di GPU1 (`set -e`) si è arrestato prima di avviare `xxl-k5000-transformer-10M-n4096`.

### 4.1 Tabella completa dei 29 run completati

| `run_id` | $\kappa$ | Arch | Scale | `best_f1` | `top1` | `topk` | `fallb` | `p50ms` | `subopt` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tiny-k20-resnet-100K-n16384` | 20 | `resnet` | `100K` | 0.611 | 0.082 | 0.211 | 0.789 | 2.38 | `2.37e-13` |
| `tiny-k20-resnet-1M-n2048` | 20 | `resnet` | `1M` | 0.620 | 0.090 | 0.250 | 0.750 | 2.52 | `2.37e-13` |
| `tiny-k20-resnet-1M-n8192` | 20 | `resnet` | `1M` | 0.620 | 0.090 | 0.250 | 0.750 | 2.48 | `2.37e-13` |
| `tiny-k20-resnet-1M-n16384` | 20 | `resnet` | `1M` | 0.620 | 0.090 | 0.250 | 0.750 | 2.48 | `2.37e-13` |
| `tiny-k20-resnet-10M-n16384` | 20 | `resnet` | `10M` | 0.621 | 0.078 | 0.223 | 0.777 | 2.45 | `2.37e-13` |
| `tiny-k20-transformer-1M-n16384` | 20 | `transformer` | `1M` | 0.454 | 0.023 | 0.066 | 0.934 | 3.38 | `2.37e-13` |
| `tiny-k20-transformer-10M-n16384` | 20 | `transformer` | `10M` | 0.464 | 0.031 | 0.070 | 0.930 | 4.70 | `2.37e-13` |
| `tiny-k20-ssm-1M-n16384` | 20 | `ssm` | `1M` | 0.433 | 0.008 | 0.055 | 0.945 | 5.33 | `2.37e-13` |
| `tiny-k20-ssm-10M-n16384` | 20 | `ssm` | `10M` | 0.410 | 0.016 | 0.055 | 0.945 | 9.00 | `2.37e-13` |
| `medium-k100-resnet-100K-n16384` | 100 | `resnet` | `100K` | 0.502 | 0.004 | 0.016 | 0.984 | 3.60 | `2.39e-13` |
| `medium-k100-resnet-1M-n2048` | 100 | `resnet` | `1M` | 0.506 | 0.004 | 0.016 | 0.984 | 3.35 | `2.39e-13` |
| `medium-k100-resnet-1M-n8192` | 100 | `resnet` | `1M` | 0.506 | 0.004 | 0.016 | 0.984 | 3.41 | `2.39e-13` |
| `medium-k100-resnet-1M-n16384` | 100 | `resnet` | `1M` | 0.506 | 0.004 | 0.016 | 0.984 | 3.42 | `2.39e-13` |
| `medium-k100-resnet-10M-n16384` | 100 | `resnet` | `10M` | 0.505 | 0.004 | 0.016 | 0.984 | 3.76 | `2.39e-13` |
| `medium-k100-transformer-1M-n16384` | 100 | `transformer` | `1M` | 0.364 | 0.000 | 0.000 | 1.000 | 4.20 | `2.39e-13` |
| `medium-k100-transformer-10M-n16384` | 100 | `transformer` | `10M` | 0.373 | 0.000 | 0.000 | 1.000 | 5.63 | `2.39e-13` |
| `medium-k100-ssm-1M-n16384` | 100 | `ssm` | `1M` | 0.387 | 0.000 | 0.000 | 1.000 | 9.08 | `2.39e-13` |
| `medium-k100-ssm-10M-n16384` | 100 | `ssm` | `10M` | 0.351 | 0.000 | 0.000 | 1.000 | 15.16 | `2.39e-13` |
| `large-k500-resnet-1M-n16384` | 500 | `resnet` | `1M` | 0.426 | 0.000 | 0.000 | 1.000 | 4.35 | `6.31e-13` |
| `large-k500-resnet-10M-n16384` | 500 | `resnet` | `10M` | 0.429 | 0.000 | 0.000 | 1.000 | 6.22 | `6.31e-13` |
| `large-k500-transformer-1M-n16384` | 500 | `transformer` | `1M` | 0.303 | 0.000 | 0.000 | 1.000 | 5.20 | `6.31e-13` |
| `large-k500-transformer-10M-n16384` | 500 | `transformer` | `10M` | 0.289 | 0.000 | 0.000 | 1.000 | 6.31 | `6.31e-13` |
| `large-k500-ssm-1M-n16384` | 500 | `ssm` | `1M` | 0.290 | 0.000 | 0.000 | 1.000 | 21.62 | `6.31e-13` |
| `large-k500-ssm-10M-n16384` | 500 | `ssm` | `10M` | 0.291 | 0.000 | 0.000 | 1.000 | 39.64 | `6.31e-13` |
| `xl-k2000-resnet-1M-n8192` | 2000 | `resnet` | `1M` | 0.405 | 0.000 | 0.000 | 1.000 | 9.76 | `8.68e-12` |
| `xl-k2000-resnet-10M-n8192` | 2000 | `resnet` | `10M` | 0.406 | 0.000 | 0.000 | 1.000 | 17.68 | `8.68e-12` |
| `xl-k2000-transformer-1M-n8192` | 2000 | `transformer` | `1M` | 0.269 | 0.000 | 0.000 | 1.000 | 9.41 | `8.68e-12` |
| `xl-k2000-transformer-10M-n8192` | 2000 | `transformer` | `10M` | 0.258 | 0.000 | 0.000 | 1.000 | 11.13 | `8.68e-12` |
| `xxl-k5000-resnet-1M-n4096` | 5000 | `resnet` | `1M` | 0.399 | 0.000 | 0.000 | 1.000 | 41.07 | `4.31e-12` |

### 4.2 Principali evidenze scientifiche dai 29 run

1. **Superiorità sistematica di `resnet` su `transformer` e `ssm`:**
   - A parità di $\kappa$ e scala dei parametri, `resnet` ottiene costantemente il `best_f1` più alto (es. a $\kappa=20$ con `1M` e `n=16384`: `0.620` per `resnet` contro `0.454` per `transformer` e `0.433` per `ssm`; a $\kappa=500$ con `1M`: `0.426` per `resnet` contro `0.303` per `transformer` e `0.290` per `ssm`; a $\kappa=2000$ con `1M`: `0.405` per `resnet` contro `0.269` per `transformer`).
   - È anche la sola architettura a raggiungere `zt_topk_hit_rate > 0` a $\kappa=100$ (`0.016`, `fallb = 0.984` contro `1.000` di `transformer` e `ssm`), mentre a $\kappa=20$ (`1M`) raggiunge `topk = 0.250` e `top1 = 0.090` (`fallb = 0.750`).
   - Sul piano della latenza mediana (`zt_latency_ms_p50`), `resnet` è più veloce di `ssm` in tutti i regimi (es. a $\kappa=500$, `1M`: `4.35 ms` vs `21.62 ms`; `10M`: `6.22 ms` vs `39.64 ms`) e generalmente più rapido o competitivo rispetto a `transformer`.

2. **Divergenza tra `best_f1` per-vincolo e `zt_topk_hit_rate` combinatorio all'aumentare di $\kappa$:**
   - Il `best_f1` calcolato sui singoli vincoli degrada in modo relativamente dolce all'aumentare di $\kappa$: su `resnet` (`1M`) passa da `0.620` ($\kappa=20$) a `0.506` ($\kappa=100$), `0.426` ($\kappa=500$), `0.405` ($\kappa=2000$) e `0.399` ($\kappa=5000$).
   - Al contrario, la probabilità di indovinare l'**intero insieme attivo esatto** entro i primi `topk=8` candidati certificabili crolla rapidamente: `0.250` a $\kappa=20$, `0.016` a $\kappa=100$ e `0.000` per $\kappa \in \{500, 2000, 5000\}$.
   - **Implicazione metodologica:** un punteggio $F_1$ a livello di singolo vincolo intorno a `0.40–0.62` **non** implica automaticamente un elevato tasso di *hit* combinatorio esatto quando il numero di vincoli $\kappa$ cresce e il fascio `topk` è stretto (`topk=8`). Senza certificazione KKT, un sistema basato su predizione neurale pura rischierebbe errori combinatori non rilevati; con la certificazione Zero-Trust, la subottimalità certificata resta contenuta tra `2.37e-13` e `8.68e-12` su tutti i 29 run.

3. **Saturazione rispetto alla dimensione del dataset (`2048`, `8192`, `16384`) e alla scala (`100K`, `1M`, `10M`) nei regimi testati:**
   - Su `tiny-k20-resnet-1M` e `medium-k100-resnet-1M`, variando la dimensione del dataset da `2048` a `8192` e `16384`, `best_f1`, `top1`, `topk` e `fallb` rimangono praticamente invariati (`0.620` / `topk=0.250` / `fallb=0.750` a $\kappa=20$; `0.506` / `topk=0.016` / `fallb=0.984` a $\kappa=100$).
   - Anche il passaggio da `100K` a `1M` e `10M` mostra miglioramenti marginali o plateau a parità di epoche e iperparametri, mentre aumenta la latenza `p50` al crescere di $\kappa$ e della dimensione del modello (raggiungendo `41.07 ms` su `xxl-k5000-resnet-1M-n4096`).

---

## 5. Artefatti Generati, Limiti Noti e Prossimi Passi

### Artefatti e stato della pipeline di aggregazione
- Durante l'aggregazione finale (`experiments/h8_scaling_laws.py`), sono stati generati `results/data/h8_scaling_samples.csv` e `results/tables/h8_scaling_summary.tex`, e l'archivio `/kaggle/working/h8_kaggle_results.tar.gz` è stato creato.
- La generazione delle figure in `scripts/make_figures.py` ha sollevato `KeyError: 'osqp_p50_ms'` perché la chiave `osqp_p50_ms` non era presente nei record aggregati in quel passaggio.

### Limiti noti e direzioni di lavoro successive
1. **Completamento dei due run a $\kappa=5000$ con scala `10M`:** rilanciare `xxl-k5000-resnet-10M-n4096` e `xxl-k5000-transformer-10M-n4096` con `batch-size` ridotto (es. `16`) per evitare l'OOM su Tesla T4.
2. **Allineamento di `make_figures.py` e metriche di confronto con i solver:** gestire in modo difensivo la chiave `osqp_p50_ms` (o popolare le metriche di latenza dei solver di riferimento) così da generare senza errori `h8_scaling_laws.png` e le tabelle comparative complete.
3. **Analisi del fascio Top-$K$ e del regime in anello chiuso (*closed-loop*):** valutare l'effetto di valori di `topk` più ampi (es. `16`, `32`, `64`) ai $\kappa$ più elevati e confrontare i risultati su campioni i.i.d. con traiettorie MPC consecutive in cui la persistenza dell'insieme attivo tra passi temporali contigui può ridurre ulteriormente il *fallback rate*.
