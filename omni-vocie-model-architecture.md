# OmniVoice Model Architecture

## Technical architecture, training pipeline, inference algorithm, and implementation notes

> **Primary source:** Han Zhu et al., *OmniVoice: Towards Omnilingual
> Zero-Shot Text-to-Speech with Diffusion Language Models*,
> arXiv:2604.00688v3, 21 April 2026.\
> **Repository referenced by the paper:**
> https://github.com/k2-fsa/OmniVoice\
> **Scope:** This document explains the architecture and methods
> described in the paper. Details not specified by the paper are
> explicitly marked as implementation considerations or unknowns rather
> than presented as facts.

------------------------------------------------------------------------

## 1. Executive summary

OmniVoice is a massively multilingual, zero-shot text-to-speech (TTS)
system. Its defining architectural choice is a **single-stage, discrete,
non-autoregressive (NAR) masked-diffusion language model**.

Given a text instruction/transcript and, optionally, a reference speech
prompt, the model predicts a matrix of discrete acoustic tokens. The
matrix has a time dimension and multiple codec-codebook dimensions. The
default model described in the paper uses eight acoustic codebooks
extracted with the Higgs Audio tokenizer.

A bidirectional Transformer sees the text, the known acoustic prompt,
and the partially masked target acoustic sequence. It predicts
distributions for masked positions. During inference, an iterative
unmasking algorithm gradually fills the target sequence. Finally, the
acoustic tokenizer's decoder reconstructs waveform audio from the
completed acoustic tokens.

The model's main design contributions are:

1.  **Direct text-to-acoustic-token prediction:** no separate
    text-to-semantic-token model followed by a semantic-to-acoustic
    model.
2.  **Full-codebook random masking:** masked positions are sampled
    across all codebooks, and loss is computed over masked entries
    throughout the codebook matrix.
3.  **LLM initialization:** the bidirectional Transformer backbone is
    initialized from Qwen3-0.6B weights to transfer linguistic
    knowledge.
4.  **Multilingual data scaling:** training on a curated 581K-hour
    corpus spanning 646 languages.
5.  **Multi-dimensional control:** prompt denoising,
    speaker-attribute-based voice design, paralinguistic control, and
    phonetic overrides.

## 2. High-level architecture

``` mermaid
flowchart TD
    A["Text input"] --> B["Instruction + transcript"]
    B --> C["LLM subword tokenizer"]
    C --> D["Text token embeddings"]

    E["Optional reference audio"] --> F["Higgs Audio tokenizer encoder"]
    F --> G["8-codebook acoustic prompt tokens"]
    G --> H["Codebook-specific embeddings"]

    I["Target acoustic token slots"] --> J["Initialize as MASK tokens"]
    J --> K["Masked target acoustic embeddings"]
    H --> L["Sum codebook embeddings at each time step"]
    K --> L

    D --> M["Joint sequence construction"]
    L --> M
    M --> N["Bidirectional Transformer"]
    N --> O["8 independent codebook prediction heads"]
    O --> P["Per-codebook token probability distributions"]
    P --> Q["Iterative confidence-based unmasking"]
    Q --> R["Completed acoustic token matrix"]
    R --> S["Higgs Audio tokenizer decoder"]
    S --> T["Generated waveform"]
```

The diagram is a conceptual view of the paper's data flow. It does not
imply that every preprocessing operation is a separately learned neural
network.

### 2.1 What enters the model?

The paper defines two principal inputs:

-   **Text token sequence, `Y`:** concatenated instruction and
    transcript tokens.
-   **Acoustic token matrix, `X`:** a matrix with shape `T × C`, where
    `T` is the number of acoustic time steps and `C` is the number of
    codebooks.

For the reported configuration, `C = 8`.

The acoustic matrix is divided along the time axis:

-   `X_prompt`: the known prefix acoustic context.
-   `X_target`: the target segment to be generated.

During training, selected entries in `X_target` are replaced by a
special mask token. The model must recover the original values using the
text, prompt, and any unmasked target tokens.

### 2.2 The single-stage design

A conventional cascaded discrete TTS design can be represented as:

``` mermaid
flowchart LR
    A["Text"] --> B["Semantic token model"]
    B --> C["Semantic tokens"]
    C --> D["Acoustic token model"]
    D --> E["Acoustic tokens"]
    E --> F["Audio decoder"]
    F --> G["Waveform"]
```

OmniVoice removes the intermediate semantic-token generation stage:

``` mermaid
flowchart LR
    A["Text + acoustic prompt"] --> B["Masked acoustic-token Transformer"]
    B --> C["Acoustic tokens"]
    C --> D["Audio tokenizer decoder"]
    D --> E["Waveform"]
```

The paper motivates this design by identifying two drawbacks of cascaded
pipelines:

-   **Error propagation:** mistakes in semantic prediction can affect
    the acoustic stage.
-   **Information bottleneck:** a low-bitrate semantic representation
    can discard fine acoustic details.

OmniVoice instead learns a direct mapping from text and acoustic context
to multi-codebook acoustic tokens.

------------------------------------------------------------------------

## 3. Acoustic representation and tokenizer

### 3.1 Multi-codebook acoustic tokens

The paper uses the Higgs Audio tokenizer to encode speech into **eight
codebooks**.

Represent the acoustic sequence as:

\[ X `\in `{=tex}`\mathbb{N}`{=tex}\^{T `\times `{=tex}C},
`\qquad `{=tex}C=8 \]

where:

-   `T` is the number of acoustic frames/time steps.
-   `C` is the number of codebooks.
-   `x[t,c]` is the discrete token ID at time step `t` in codebook `c`.

Each time step therefore has eight discrete token IDs, one per codebook.

The codebooks provide a structured discrete representation of audio. The
paper does not provide a complete description of the tokenizer's
internal architecture, codebook vocabulary sizes, frame rate, or
waveform decoder internals. Those details should be taken from the
relevant Higgs Audio tokenizer implementation and checkpoint
configuration.

### 3.2 Encoding and decoding

Conceptually, the tokenizer provides two operations:

``` text
encode_audio(waveform) -> acoustic_tokens[T, 8]
decode_audio(acoustic_tokens[T, 8]) -> waveform
```

During training, the encoder supplies target acoustic tokens. During
inference, the decoder converts the completed predicted token matrix
back into audio.

The tokenizer is a distinct component from the Transformer. OmniVoice
predicts discrete token IDs; it does not directly emit waveform samples.

### 3.3 Why multiple codebooks matter

A single time step is represented by a tuple of codebook tokens. The
model must therefore predict a distribution for each codebook, rather
than a single categorical distribution for the entire time step.

This is why the architecture has:

-   Codebook-specific input embeddings.
-   A shared Transformer representation.
-   Separate codebook-specific prediction heads.

------------------------------------------------------------------------

## 4. Text and acoustic embedding architecture

### 4.1 Text embedding

The text sequence `Y` contains instruction tokens followed by transcript
tokens. Text is tokenized with the subword tokenizer associated with the
pretrained LLM.

The paper highlights this choice because it avoids requiring a separate
language-specific grapheme-to-phoneme pipeline or language-specific text
normalization for the model's general multilingual text input.

The text token IDs are transformed into embeddings by a text embedding
layer.

### 4.2 Acoustic embeddings

Each codebook has its own embedding layer. If the codebook count is `C`,
the model has `C` codebook-specific embedding tables.

For time step `t`, the codebook embeddings are summed:

\[ e_t\^{audio} = `\sum`{=tex}*{c=1}\^{C} E_c(x*{t,c}) \]

where:

-   `E_c` is the embedding table for codebook `c`.
-   `x[t,c]` is the token ID for codebook `c` at time `t`.
-   `e_audio[t]` is the unified acoustic embedding at time `t`.

A masked acoustic position uses the special mask token representation
for that codebook.

**Important:** The paper says that the embeddings of all codebooks at
the same temporal position are summed to form a unified embedding. It
does not describe concatenating all eight embedding vectors into one
larger vector.

### 4.3 Joint model input

The model receives text embeddings and acoustic embeddings in a combined
sequence arrangement. Figure 1 depicts the instruction and transcript
tokens together with the acoustic prompt and masked target segments.

The paper establishes the high-level sequence organization, but does not
fully specify every positional encoding, separator token, padding
convention, or exact tensor-packing implementation. Consult the released
implementation for those details.

------------------------------------------------------------------------

## 5. Bidirectional Transformer backbone

### 5.1 Backbone and initialization

OmniVoice uses a **bidirectional Transformer** initialized from the
pretrained **Qwen3-0.6B** model.

The paper states that the backbone is structurally identical to a
standard autoregressive LLM, enabling direct transfer of pretrained
weights. Although Qwen3 was originally trained with a causal attention
mask, OmniVoice uses a bidirectional architecture for masked
acoustic-token recovery.

This is a key distinction:

-   The pretrained source model is autoregressive.
-   The OmniVoice speech-generation backbone is bidirectional.
-   The model's generation procedure is non-autoregressive iterative
    refinement, not next-token autoregressive decoding.

The authors report that the transferred linguistic knowledge improves
speech intelligibility.

### 5.2 Why bidirectional attention?

In masked prediction, the model must recover a missing token using the
available context on both sides of that position. Bidirectional
attention allows it to use:

-   The text instruction and transcript.
-   The reference acoustic prompt.
-   Known acoustic tokens before the masked position.
-   Known acoustic tokens after the masked position.
-   Other currently visible codebook tokens.

This is naturally suited to iterative masked-token reconstruction.

### 5.3 Shared hidden representation and output heads

The Transformer produces contextual hidden states. The output layer
contains `C` independent prediction heads:

\[ P_c(x\_{t,c}`\mid `{=tex}X,Y;`\theta`{=tex}) \]

Each head maps the corresponding hidden representation to a probability
distribution over the vocabulary of its codebook.

For eight codebooks, the model has eight codebook-specific output heads.

The paper does not provide all head dimensions or vocabulary sizes in
its architecture description; these should be checked in the
implementation/checkpoint configuration.

------------------------------------------------------------------------

## 6. Training objective: discrete masked diffusion

### 6.1 Training example construction

For a training sample, the system has:

1.  Instruction and transcript text tokens.
2.  Acoustic tokens obtained from the speech tokenizer.
3.  A prompt segment that remains visible.
4.  A target segment whose entries are randomly masked.

Let the full acoustic token matrix be:

\[ X `\in `{=tex}`\mathbb{N}`{=tex}\^{T `\times `{=tex}C} \]

The target segment begins after the prompt length `T_p`. A mask set `M`
identifies the masked target entries:

\[ M `\subseteq `{=tex}{(t,c): t `\in [T_p+1,T]`{=tex}, c
`\in [1,C]`{=tex}} \]

The model predicts the original token at each masked position.

### 6.2 Full-codebook random masking

This is one of OmniVoice's central contributions.

For every entry in the acoustic token matrix, the training process
independently samples a binary mask:

\[ m\_{i,j} `\sim `{=tex}`\operatorname{Bernoulli}`{=tex}(p_t) \]

For each training instance, the masking ratio is itself sampled:

\[ p_t `\sim `{=tex}`\mathcal{U}`{=tex}(0,1) \]

Thus, the masking ratio varies across training examples. On average,
approximately 50% of entries are masked.

Masking is applied stochastically across all codebooks rather than
selecting only one codebook layer for loss computation.

### 6.3 Comparison with per-layer masking

**Per-layer strategy:**

-   Selects a codebook layer for a training example.
-   Masks tokens according to a layer-specific schedule.
-   Computes loss only for the selected layer.
-   Can leave other layers masked without contributing their tokens to
    the loss.

**OmniVoice full-codebook strategy:**

-   Samples masks across the complete time-by-codebook matrix.
-   Computes loss over masked entries across all codebooks.
-   Provides denser supervision per training iteration.

The paper describes this as enabling up to `C` times more loss
computation than a single-layer strategy, where `C` is the number of
codebooks.

``` mermaid
flowchart TB
    A["Acoustic token matrix: time × codebook"] --> B["Sample one masking ratio for the example"]
    B --> C["Independently sample mask values for matrix entries"]
    C --> D["Replace selected target entries with MASK"]
    D --> E["Bidirectional Transformer"]
    E --> F["Predict distributions for all codebooks"]
    F --> G["Compute cross-entropy on masked entries"]
    G --> H["Backpropagate and update parameters"]
```

### 6.4 Loss function

The training objective is negative log-likelihood over masked acoustic
positions:

\[ `\mathcal{L}`{=tex} = -`\sum`{=tex}*{(t,c)`\in `{=tex}M}
`\log `{=tex}P(x*{t,c}`\mid `{=tex}X,Y;`\theta`{=tex}) \]

where:

-   `x[t,c]` is the ground-truth token.
-   `M` is the set of masked positions in the target segment.
-   `P` is the predicted probability for the correct token.
-   `θ` represents model parameters.

The loss is computed on masked acoustic tokens, not on every visible
token.

### 6.5 Why this is called diffusion language modeling

The model learns to reconstruct increasingly complete discrete sequences
from masked versions. At inference, it begins with masked target
positions and progressively reveals token values.

This is a discrete masked-diffusion or diffusion-language-model-style
process. It is not continuous Gaussian diffusion over waveform samples
or mel spectrograms.

------------------------------------------------------------------------

## 7. LLM initialization and intelligibility

Single-stage discrete NAR models can struggle with intelligibility.
OmniVoice addresses this by initializing its Transformer backbone from
Qwen3-0.6B.

The paper's rationale is:

1.  A pretrained LLM already contains broad linguistic representations.
2.  The Transformer backbone is structurally compatible with standard AR
    LLM weights.
3.  Those weights are transferred to the OmniVoice backbone.
4.  The model is trained with a bidirectional masked-token objective.
5.  The transferred linguistic knowledge acts as a strong prior for
    text-to-speech mapping.

The authors report lower WER with LLM initialization than with random
initialization, even after tuning the learning rate for randomly
initialized models.

This does **not** mean OmniVoice runs Qwen3 as a separate
text-generation model at inference. The LLM supplies the initialized
Transformer backbone; OmniVoice's trained model predicts acoustic
tokens.

------------------------------------------------------------------------

## 8. Inference: iterative unmasking

### 8.1 Overview

Inference starts with the text and an acoustic prompt, if one is
provided. The target acoustic segment is initialized with mask tokens.
The Transformer repeatedly predicts distributions for masked positions
and progressively commits selected positions to token IDs.

The paper's default configuration uses:

-   `N = 32` unmasking steps.
-   Time-shift parameter `τ = 0.1`.
-   Confidence sampling temperature `T = 5`.
-   Classifier-free guidance scale `2`.
-   A layer penalty that encourages lower codebook layers to be unmasked
    first.

### 8.2 Unmasking schedule

The cumulative proportion of tokens unmasked after step `n` is:

\[ r_n = `\frac{\tau \cdot (n/N)}`{=tex}
{1+(`\tau-1`{=tex})`\cdot`{=tex}(n/N)} \]

where `N = 32` and `τ = 0.1`.

The fraction newly unmasked at step `n` is:

\[ k_n = r_n-r\_{n-1}, `\qquad `{=tex}r_0=0 \]

This schedule determines how much of the target matrix is revealed at
each iteration.

### 8.3 Position selection

At each iteration:

1.  Run the model on the current partially masked sequence.
2.  Obtain token distributions for masked positions.
3.  Derive confidence scores in log-softmax space.
4.  Apply temperature `T = 5` when sampling positions.
5.  Select the number of positions prescribed by the unmasking schedule.
6.  Apply a layer penalty to encourage lower-layer codebooks to be
    unmasked first.

The paper says that positions are sampled from confidence scores in
log-softmax space. The temperature introduces stochasticity into
position selection.

### 8.4 Token assignment

After positions have been selected, token identities are assigned
deterministically using the argmax of each selected position's predicted
probability distribution:

\[ `\hat{x}`{=tex}\_{t,c} = `\arg`{=tex}`\max`{=tex}\_v
P_c(v`\mid `{=tex}X,Y;`\theta`{=tex}) \]

Thus, the method uses stochasticity for **which positions** are
selected, but argmax for **which token IDs** are committed at those
positions.

### 8.5 Classifier-free guidance

The paper applies classifier-free guidance (CFG) in log-softmax space
with guidance scale 2.

CFG combines conditional and unconditional predictions to strengthen
conditioning. The paper does not spell out every implementation-level
detail of the conditional/unconditional branch construction in the
architecture section; the exact formula and handling should be verified
against the released inference code.

### 8.6 Inference sequence diagram

``` mermaid
sequenceDiagram
    autonumber
    participant U as Caller / TTS application
    participant P as Text and prompt preparation
    participant T as OmniVoice Transformer
    participant H as Higgs Audio decoder

    U->>P: Text, instruction, optional reference audio
    P->>P: Tokenize text
    opt Reference audio provided
        P->>P: Encode prompt into 8-codebook tokens
    end
    P->>P: Estimate target duration and create masked target
    loop Iterative unmasking (default 32 steps)
        P->>T: Text + prompt + current masked acoustic matrix
        T->>T: Bidirectional Transformer forward pass
        T-->>P: Eight codebook probability distributions
        P->>P: Apply CFG and layer penalty
        P->>P: Select positions using confidence sampling
        P->>P: Assign selected tokens using argmax
        P->>P: Update acoustic matrix
    end
    P->>H: Completed acoustic token matrix
    H-->>U: Generated waveform
```

### 8.7 Duration estimation

The paper estimates target duration using script-dependent character
weights.

Each character `c` has a duration weight `w(c)`. Define:

\[ W\_{`\text{target}`{=tex}} =
`\sum`{=tex}\_{c`\in`{=tex}`\text{Target}`{=tex}}w(c) \]

\[ W\_{`\text{prompt}`{=tex}} =
`\sum`{=tex}\_{c`\in`{=tex}`\text{Prompt}`{=tex}}w(c) \]

Then:

\[ D\_{`\text{target}`{=tex}} = D\_{`\text{prompt}`{=tex}} `\cdot`{=tex}
`\frac{W_{\text{target}}}{W_{\text{prompt}}}`{=tex} \]

The weights account for differences across writing systems, such as CJK
and Latin scripts. The paper does not list the complete weight table in
the main method description.

Duration estimation is important because the model needs a target
acoustic sequence length before iterative token generation can proceed.

------------------------------------------------------------------------

## 9. Multi-dimensional controllability

OmniVoice supports controls over acoustic conditions, speaker identity,
and linguistic realization.

### 9.1 Acoustic control: prompt denoising

Reference audio may contain noise or reverberation. During training, a
subset of prompt segments is augmented with synthetic noise and
reverberation and paired with the instruction token:

``` text
<|denoise|>
```

The task teaches the model to preserve speaker identity while avoiding
reproduction of unwanted recording artifacts.

The paper reports that prompt denoising improves UTMOS from 4.23 to 4.32
in the reported LibriSpeech-PC ablation, while SIM-o decreases from
0.697 to 0.668. This is consistent with the goal of producing cleaner
audio rather than exactly reproducing the noisy prompt's acoustic
conditions.

### 9.2 Identity control: speaker-attribute voice design

OmniVoice can generate a voice from speaker attributes without requiring
an audio prompt. The paper lists attributes such as:

-   Gender.
-   Age.
-   Pitch.
-   Accent or dialect.

These attributes are included in the instruction sequence. The model
learns to condition its acoustic-token predictions on the requested
voice characteristics.

The paper does not provide a complete canonical schema or exhaustive
list of supported attribute values.

### 9.3 Linguistic control: paralinguistics

The training data includes affective and non-verbal speech cues. The
paper gives laughter as an example of a paralinguistic behavior.

This allows the model to represent vocal behavior beyond plain lexical
content.

### 9.4 Linguistic control: phonetic overrides

A hybrid text format permits explicit pronunciation guidance for
difficult cases.

The paper describes:

-   Pinyin for Chinese.
-   Phonemes from the CMU pronunciation dictionary for English.

During training, characters or words are stochastically replaced with
corresponding phonetic transcriptions. At inference, explicit phonetic
input can help control pronunciation of ambiguous characters, specialist
vocabulary, and other corner cases.

------------------------------------------------------------------------

## 10. Multilingual data and balancing

### 10.1 Training corpus

The multilingual model is trained on a curated dataset assembled from 50
open-source datasets. The paper reports:

-   **581K hours** of audio.
-   **646 supported languages**.
-   Data from multilingual and language-specific speech resources.
-   Speech restoration for degraded audio.
-   Rule-based filtering to remove invalid transcriptions.

The paper's appendix lists the source datasets. Examples include Emilia,
LibriTTS, Common Voice, FLEURS, GigaSpeech 2, IndicVoices-R, and
multiple regional-language corpora.

### 10.2 Language-level resampling

The corpus has a long-tail distribution: a small number of languages
have much more data than others.

To improve low-resource language exposure, the authors apply
language-level resampling. For language `i`, the repetition factor is:

\[ r_i = `\max`{=tex}`\left`{=tex}( 1, `\operatorname{round}`{=tex}
`\left[
\left(\frac{D_{\max}}{D_i}\right)^{1-\beta}
\right]`{=tex}`\right`{=tex}) \]

where:

-   `D_i` is the total duration for language `i`.
-   `D_max` is the maximum duration among languages.
-   `β` controls distribution smoothing.

The paper uses:

\[ `\beta=0.8`{=tex} \]

A value closer to 1 preserves more of the natural long-tail
distribution; a value closer to 0 moves toward a more uniform
distribution.

### 10.3 Text processing

The model uses the pretrained LLM's subword tokenizer. The authors
emphasize that this avoids the need for a language-specific G2P pipeline
and separate language-specific text normalization as a prerequisite for
the model's general multilingual text input.

The paper separately notes that complex numeric sequences and
mathematical patterns remain a limitation and suggests an external
text-normalization front-end as a possible improvement.

------------------------------------------------------------------------

## 11. Training configuration reported in the paper

  Setting                         Reported configuration
  ------------------------------- ------------------------
  Transformer initialization      Qwen3-0.6B
  Transformer attention           Bidirectional
  Audio tokenizer                 Higgs Audio tokenizer
  Acoustic codebooks              8
  Optimizer                       AdamW
  Peak learning rate              `1e-4`
  Learning-rate schedule          Cosine
  Warmup                          3% of total steps
  Precision                       BF16
  Sequence packing                8192 tokens per GPU
  Training hardware               8 × H800 GPUs
  Multilingual training updates   2 million
  Bilingual Emilia updates        300,000
  Multilingual training time      9.66 days
  Bilingual training time         1.33 days

The paper reports two training variants:

1.  **OmniVoice-Emilia:** trained on Chinese and English subsets of
    Emilia for controlled comparison with prior systems. Prompt
    denoising is omitted in this variant.
2.  **Multilingual OmniVoice:** trained on the 581K-hour multilingual
    corpus.

The values above describe the experiments in the paper, not necessarily
the requirements for fine-tuning a released checkpoint.

------------------------------------------------------------------------

## 12. End-to-end training pipeline

``` mermaid
flowchart TD
    A["Open-source multilingual speech datasets"] --> B["Dataset aggregation"]
    B --> C["Speech restoration for degraded samples"]
    C --> D["Rule-based transcript filtering"]
    D --> E["Language-level balancing / resampling"]

    E --> F["Audio and transcript examples"]
    F --> G["Higgs Audio tokenizer"]
    G --> H["8-codebook acoustic token matrix"]

    F --> I["Instruction + transcript"]
    I --> J["LLM subword tokenizer"]

    H --> K["Prompt / target segmentation"]
    J --> L["Text embeddings"]
    K --> M["Full-codebook random masking"]
    M --> N["Codebook-specific acoustic embeddings"]
    L --> O["Bidirectional Transformer"]
    N --> O
    O --> P["Eight prediction heads"]
    P --> Q["Masked-position cross-entropy"]
    Q --> R["AdamW optimization"]
```

This diagram separates data preparation, tokenization, model training,
and optimization. It is a conceptual reconstruction of the paper's
training method.

------------------------------------------------------------------------

## 13. Evaluation and reported results

The paper evaluates intelligibility, speaker similarity, naturalness,
and human preference.

### 13.1 Metrics

-   **WER/CER:** speech intelligibility.
-   **SIM-o:** speaker similarity.
-   **UTMOS:** objective naturalness.
-   **CMOS:** comparative mean opinion score.
-   **SMOS:** similarity mean opinion score.

### 13.2 Benchmarks

-   LibriSpeech-PC.
-   Seed-TTS (English and Chinese).
-   MiniMax-Multilingual-24.
-   FLEURS-Multilingual-102.

### 13.3 Selected results

On FLEURS-Multilingual-102, the paper reports:

  -----------------------------------------------------------------------
  Model                 Average CER Languages with CER Languages with CER
                                                  ≤ 5%              ≤ 10%
  -------------- ------------------ ------------------ ------------------
  Ground truth                5.11%                 75                 92

  OmniVoice                   4.00%                 82                 95
  -----------------------------------------------------------------------

The paper cautions that these results do not mean generated speech is
better than ground truth in every language; they also note that some
existing ASR evaluation models have measurement limitations.

### 13.4 Inference speed

The paper reports inference on an H20 GPU using PyTorch, with a 3-second
prompt generating 10 seconds of audio.

  --------------------------------------------------------------------------
       Inference    Batch 1 RTF    Batch 2 RTF    Batch 4 RTF    Batch 8 RTF
           steps                                              
  -------------- -------------- -------------- -------------- --------------
              16         0.0319         0.0263         0.0235         0.0224

              32         0.0598         0.0486         0.0436         0.0414
  --------------------------------------------------------------------------

RTF is real-time factor; lower is faster. These figures are specific to
the paper's hardware and experimental setup and should not be assumed
for other GPUs or deployment configurations.

The appendix also compares 8, 16, 32, and 64 inference steps. Quality
generally improves as more refinement steps are used, with 32 steps
presented as the default balance.

------------------------------------------------------------------------

## 14. Architectural strengths and trade-offs

### Strengths

1.  **No semantic-token bottleneck:** direct text-to-acoustic-token
    prediction avoids a separate semantic representation stage.
2.  **Bidirectional context:** masked positions can use information from
    both sides of the acoustic sequence.
3.  **LLM linguistic prior:** Qwen3 initialization improves
    intelligibility compared with random initialization in the reported
    experiments.
4.  **Dense multi-codebook supervision:** full-codebook random masking
    trains all codebooks in each example.
5.  **Multilingual scaling:** one shared model is trained across 646
    languages.
6.  **Flexible conditioning:** reference audio, speaker attributes,
    denoising, paralinguistics, and phonetic guidance are supported.
7.  **Parallel refinement:** the model predicts many masked positions in
    a forward pass rather than emitting every acoustic token strictly
    one at a time.

### Trade-offs and limitations

1.  **Repeated Transformer passes:** iterative unmasking requires
    multiple forward passes. The paper's default is 32 steps.
2.  **Target-length estimation:** the system needs an acoustic target
    length; the paper uses script-dependent duration weights.
3.  **Discrete-token decoding:** the authors note that comparable
    step-reduction techniques to flow distillation for continuous-space
    NAR models are not yet available for this discrete-space approach.
4.  **Data quality:** the multilingual corpus combines sources with
    heterogeneous transcription and acoustic quality.
5.  **Instruction-following limits:** voice-design flexibility is
    constrained by the diversity and quality of instruction-tuning data.
6.  **Numeric and mathematical text:** complex numeric sequences and
    mathematical patterns are not yet optimized; an external
    text-normalization front-end is suggested.
7.  **High speaker similarity misuse risk:** the paper explicitly notes
    the potential for misuse of voice synthesis.

------------------------------------------------------------------------

## 15. What the paper does not fully specify

The following details should **not** be inferred from the paper alone.
Inspect the released code and model configuration before reproducing the
architecture:

-   Exact number of Transformer layers, hidden dimension, attention
    heads, and feed-forward dimensions.
-   Exact positional encoding and position-ID construction.
-   Exact text/acoustic sequence concatenation and separator-token
    conventions.
-   Codebook vocabulary sizes and tokenizer frame rate.
-   Complete Higgs Audio tokenizer encoder/decoder architecture and
    waveform settings.
-   Full prompt and target padding, truncation, and batching behavior.
-   Exact CFG branch construction and complete inference formula.
-   Exact confidence-score normalization and implementation of the layer
    penalty.
-   Complete script-dependent duration-weight table.
-   Full instruction-token vocabulary and canonical voice-attribute
    schema.
-   Production streaming/chunking behavior and latency guarantees.

These are implementation-level questions, not reasons to assume the
paper's architecture is different.

------------------------------------------------------------------------

## 16. Practical mental model

A useful way to understand OmniVoice is:

1.  **Text tells the model what to say and how to say it.**
2.  **The acoustic prompt, when supplied, tells the model whose voice
    and acoustic context to continue.**
3.  **The target acoustic sequence begins as a matrix of unknown token
    IDs.**
4.  **The bidirectional Transformer predicts all codebook distributions
    from the currently available context.**
5.  **The unmasking scheduler selects a subset of positions to commit at
    each iteration.**
6.  **The completed eight-codebook sequence is decoded into waveform
    audio by the audio tokenizer.**

The Transformer is therefore best understood as a **masked
acoustic-token reconstruction model conditioned on text and optional
reference audio**, rather than a conventional next-token speech language
model.

------------------------------------------------------------------------

## 17. Primary references

1.  Han Zhu, Lingxuan Ye, Wei Kang, Zengwei Yao, Liyong Guo, Fangjun
    Kuang, Zhifeng Han, Weiji Zhuang, Long Lin, and Daniel Povey.
    *OmniVoice: Towards Omnilingual Zero-Shot Text-to-Speech with
    Diffusion Language Models*. arXiv:2604.00688v3, 21 April 2026.
    -   Paper: https://arxiv.org/abs/2604.00688
    -   Repository: https://github.com/k2-fsa/OmniVoice
2.  Boson AI. *Higgs Audio V2: Redefining Expressiveness in Audio
    Generation*. The OmniVoice paper cites this as the acoustic
    tokenizer source.
    -   Repository: https://github.com/boson-ai/higgs-audio

------------------------------------------------------------------------

## 18. Suggested implementation reading order

For someone intending to inspect or fine-tune OmniVoice, use this order:

1.  Find the model configuration and identify the actual Transformer
    dimensions and tokenizer vocabulary sizes.
2.  Trace the audio tokenizer encode/decode path and confirm the
    acoustic token tensor shape.
3.  Trace text tokenization and instruction formatting.
4.  Inspect the construction of the prompt and target acoustic segments.
5.  Inspect the full-codebook masking and masked-position loss
    implementation.
6.  Inspect how pretrained Qwen3 weights are mapped into the
    bidirectional backbone.
7.  Trace the iterative unmasking loop, including CFG, confidence
    sampling, temperature, and layer penalty.
8.  Verify target-duration estimation and waveform reconstruction.
9.  Only then design fine-tuning data, training schedules, and
    deployment optimizations.

This order follows the model's actual data path and helps distinguish
the paper's architecture from implementation-specific behavior.
