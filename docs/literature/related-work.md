# Related work: AI style, model activations, and Goodhart's law

Written 2026-12-07 at the user's request. Sources were read from their arXiv HTML (abstract, methods, key results,
conclusion, limitations); the background list at the end is from memory and unchecked. How each paper bears on our
project is in "For us". Our own results: findings.md §19–23, detector-plan.md.

## The four papers the user named

### 1. Kuznetsov et al., _Feature-Level Insights into Artificial Text Detection with Sparse Autoencoders_ (Findings of ACL 2025; arXiv 2503.03601)

- **Setup.** Gemma-2-2B, pre-trained Gemma Scope SAEs on the residual stream of every even layer; a text's feature
  vector = feature activations summed over tokens. XGBoost on all features, plus one-feature threshold classifiers.
  Data: COLING 2025 GenAI detection task (English, many domains and generators), RAID for attacks.
- **Results.**
  - SAE features beat raw mean-pooled activations as detector input, in-domain and on held-out subsets ("removing
    superposition helps"). Layers 8–20 work best; layer 16 is the most expressive and generalises best.
  - General features (work across domains and generators): excessive complexity (3608), assertive claims (4645),
    wordy introductions (6587), repetition / lack of conciseness (8264, near-perfect for GPT-3.5+), formality (14161).
  - Domain-specific features: overcomplicated syntax (arXiv), excessive details (finance), speculative links
    (Reddit), hallucinated facts (Wikipedia), improper tone (medicine).
  - Hardest domains: essays and reviews, where models mimic human writing. "Detecting AI-generated text is easy with a
    default prompt but becomes difficult when prompt style changes"; less formal, personalised prompts bypass the
    general features.
  - Features found for syntactic anomalies; misspelling, paraphrase and alternative-spelling attacks have no stable
    feature across domains and models.
  - Interpretation by top-activating texts and by steering single features (a GPT-4o reads the steered generations);
    their interpretations sometimes contradict Neuronpedia's labels.
- **For us.** Same tool (SAE on the residual stream, middle layers), same conclusion on where the signal sits.
  Their general features are the English counterparts of the DeepSeek habits we counted (formality, wordiness,
  repetition). Their hardest domain, essays, is ours, and their note that changing the prompt style removes the
  features matches our finding that the habits are a small part of the gap. Differences: they never control content
  (no same-content pairs), and they detect; they do not train a writer against the features.

### 2. Dugan et al., _Building Auditable AI Text Detectors with Sparse Autoencoders_ (EMNLP 2026; arXiv 2610.30006; UPenn + Google DeepMind)

- **Setup.** Train SAEs on a detector's residual stream (a fine-tuned Gemma-2-2B detector, plus Base-SAE / FT-SAE
  variants on GemmaScope). Auto-label every feature with an LLM, keep only features whose description passes a
  fidelity threshold, train logistic regression / XGBoost on those features.
- **Results.**
  - The interpretable-feature detector matches the black-box detector in distribution. Base-model SAE detectors (only
    the logistic weights trained) beat Binoculars and Fast-DetectGPT by about 8–12 F1 out of distribution. They
    follow the hypothesis that the base model learned linearly separable "AI text" features in pre-training.
  - The most predictive features are highly specific, often one or two tokens or formatting: "double colons after
    bolded markdown headers" (11 human docs vs 54,000 GPT-4o docs), "opening square bracket", the word "potential",
    "thorough". Human-side features are stylistic: sentence-initial "I", hedges ("seem"), "see" as a directive.
  - On AI peer reviews every classifier is near perfect, which they read as dataset confounds; base-model SAE
    detectors lean more on domain shortcuts (HTML attributes, licence boilerplate) than on style.
  - Faithfulness test: paraphrasing away one feature (Gemini told the feature's description) moves the logit in line
    with the feature's importance (89–99% sign agreement on peer reviews, weaker on COLING).
  - Adversarial humanisation (edit < 30% of tokens): generic "make it human" prompts flip at most 8.7% of
    predictions, often 0%. Prompts listing the active SAE features flip far more, and iterating three times flips
    60–100%.
  - Open question they raise: which features are "valid" for detection (formatting quirks consistent across AI text
    may be legitimate). Auto-interp descriptions are high recall, low precision.
- **For us.** Two direct parallels. (a) Their detectors also read corpus confounds and domain shortcuts as "AI",
  the same mechanism behind our step-0 failure. (b) Their humanisation result is Goodhart in miniature: once the
  detector's features are known and targeted, its predictions flip in 60–100% of cases. A writer optimised against
  an activation detector removes the detector's evidence, not necessarily the reader's. Their pipeline (auto-labelled
  features, user decides per feature whether it is valid) is the audit step we lacked when we used the probe as a
  reward.

### 3. Ardoin, Schäfer & Wunder, _LLM Self-Recognition: Steering and Retrieving Activation Signatures_ (ICML 2026; arXiv 2606.06315)

- **Setup.** Llama-3.1-8B, Llama-3.2-1B/3B, Ministral-3-8B. (i) Self-recognition: classify own vs human text from
  the model's own activations, on 1–2 sentence XL-Sum summaries (low entropy, length controlled). (ii) Attribution:
  add a random sparse vector to the residual stream at one middle layer during generation, then recover which vector
  was used from the activations of the text.
- **Results.**
  - Own-vs-human is linearly separable from activations even for very short, low-entropy summaries, and beats a
    perplexity baseline; it holds without the prompt (AUROC drops ≤ 1 point), where perplexity falls to chance for
    the Llama models.
  - Layer-wise LDA performance is about constant beyond the first layer: the signal is distributed through the network.
  - Classifiers trained on one news domain transfer to others ("not strongly confounded by semantics").
  - Steering with random sparse vectors gives a fingerprint recoverable at 99–100% text-level F1 on 8B models (lower on
    1B/3B) with small quality loss; sparse steering degrades quality less than dense noise. Cross-model transfer is
    limited.
  - They could not identify visible artifacts of the steering, "yet a subtle shift in distribution is inevitable".
- **For us.** Confirms two of our measurements independently: provenance is linearly readable at every layer from
  early on (our 99.5–100% from layer 6), and perplexity explains little of it (our 5–9%). It also explains why
  "perfectly separable" says nothing about readable style: a model can detect a distribution shift that no reader
  sees, as their invisible steering signature shows. Methodologically, their activation-addition at a middle layer is
  what our layer-18 steering test does, with a meaningful (human − AI) vector instead of a random one.

### 4. Bayat et al., _Steering Large Language Model Activations in Sparse Spaces_ (arXiv 2503.00177; Mila)

- **Setup.** Sparse activation steering (SAS): run contrastive prompt pairs (behaviour present / absent) through
  Gemma-2 2B/9B, encode activations with a pre-trained SAE, drop rarely active features, drop features shared by
  both sides, and take mean(positive) − mean(negative) in SAE space as the steering vector.
- **Results.** Behaviours studied: refusal, sycophancy, hallucination, corrigibility, factuality, survival instinct,
  myopic reward. SAS vectors steer them with finer control than dense vectors; larger SAEs give more monosemantic
  vectors; several behaviours can be steered at once (compositional); standard benchmarks are not degraded
  (TruthfulQA even improves with a non-hallucination vector).
- **For us.** The sparse version of our steering test. Its contrastive-pair construction is our same-content pair
  design applied in SAE space, and removing shared features is the analogue of letting content cancel inside a pair.
  If dense (human − AI) steering injects noise or era along with style, the SAS recipe on our sae18b / sae24b is the
  next variant: keep only features that differ between the sides of a pair and that the user accepts by definition.

## Further papers found while searching

- **Nicks et al., _Language Model Detectors Are Easily Optimized Against_** (ICLR 2024). RL fine-tuning of Llama-2-7B
  with a detector's "human-ness" score as reward, with a KL penalty to the start model: AUROC of the OpenAI
  RoBERTa-Large detector drops from 0.84 to 0.63 with little perplexity increase, 0.30 with a larger budget; the
  evasion transfers to detectors not used in training. **For us:** the closest published analogue of our v2 / RFT
  result; what they did not measure is what the evading text lost, which in our case was content (32–42% of main points).
- **arXiv 2505.14608 (2025; authors not checked), _Language Models Optimized to Fool Detectors Still Have a
  Distinct Style (And How to Change It)_.** Detector-guided optimisation and prompting fool standard detectors but not
  few-shot detectors in a stylistic feature space. A style-aware paraphraser (optimised for undetectability and for
  a target human style together) evades all detectors, including stylistic ones, but with enough documents per
  source the human and machine distributions separate again; they argue detection must move to multiple documents.
  **For us:** supports the user's "observe the vector space instead of a cheatable line": a distribution-level
  (style-space) check survived optimisation that broke the single-score detector. It also warns that this, too, can
  be optimised against, and that a distribution is judged better over many texts than one text at a time.

## How our results relate

| our finding (findings.md)                                                               | prior work                                                                                                                                                    |
| --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Human vs DeepSeek separable 99.5–100% at every layer from 6, same content               | Self-recognition (3): linear, distributed beyond layer 1; Dugan (2): base models hold linearly separable "AI text" features                                   |
| Perplexity explains 5–9% of the probe                                                   | Self-recognition (3): activations beat perplexity, perplexity at chance without prompt                                                                        |
| Probe reads content, irregularity and corpus surface; habits a few percent              | Dugan (2): domain shortcuts and formatting quirks; Kuznetsov (1): style features vanish when the prompt style changes                                         |
| Writer trained on the probe as reward: content loss, noise, corpus imitation (Goodhart) | Nicks et al.: RL against a detector evades it; Dugan (2): targeted removal flips 60–100%; 2505.14608: single-score detectors broken, style space holds longer |
| No single SAE feature passes noise + degraded checks                                    | Kuznetsov (1): no stable feature for misspelling / paraphrase attacks                                                                                         |
| Steering test (layer 18, human − AI vector)                                             | Konen et al. style vectors; self-recognition (3) steering; SAS (4) sparse version                                                                             |

What our work adds: Chinese text and Qwen3-4B; controls the published work lacks — same-content pairs, injected
noise of measured size, and degraded writers as a check — so we can say which features a writer exploits when trained
against an activation-based style reward, and by how much.

## Background (from memory, not checked)

- Reward over-optimisation: Gao, Schulman & Hilton 2022; Goodhart variants: Manheim & Garrabrant 2018; reward hacking:
  Skalse et al. 2022.
- Shortcut learning: Geirhos et al. 2020; detector bias against plain writing: Liang et al. 2023.
- Limits of probes: Hewitt & Liang 2019; Belinkov 2022.
- Steering: Turner et al. 2023 (activation addition); Zou et al. 2023 (representation engineering); Rimsky et al. 2024
  (contrastive activation addition); Konen et al., _Style Vectors for Steering Generative LLMs_, Findings of EACL 2024
  (verified: style vectors from recorded activations, applied at layers 18–20).
- Distribution comparison as evaluation: MAUVE, Pillutla et al. 2021.
- Sutton's "The Bitter Lesson" (2019) is about general methods and compute beating hand-built knowledge; our lesson is
  Goodhart's law / reward hacking.

## Sources

- https://arxiv.org/abs/2503.03601 — Kuznetsov et al.
- https://arxiv.org/abs/2610.30006 — Dugan et al.
- https://arxiv.org/abs/2606.06315 — Ardoin et al.
- https://arxiv.org/abs/2503.00177 — Bayat et al.
- https://proceedings.iclr.cc/paper_files/paper/2024/hash/1f9f07df0992ce21698d800eaa891bd8-Abstract-Conference.html — Nicks et al.
- https://arxiv.org/abs/2505.14608 — style-space follow-up
- https://aclanthology.org/2024.findings-eacl.52 — Konen et al.
