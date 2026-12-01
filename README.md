# NL-LLM-test — a Dutch writing benchmark for LLMs

> Also known by its Dutch name, *Taaltoets Nederlands*. This repository is written in English, but
> the test itself is Dutch: the tasks, the prompts the models receive and the judge's instructions
> are in Dutch, because that is what is being measured.

**Nederlands:** welk AI-model schrijft het beste Nederlands? NL-LLM-test is een open benchmark
die meet hoe goed taalmodellen (LLM's) Nederlandse teksten verbeteren en zelf schrijven: van
ChatGPT en Claude tot de gekwantiseerde modellen die je lokaal draait in LM Studio of Ollama. Alle
taken, de code en elk antwoord staan hier, en iedereen kan de uitslag narekenen. Uitleg en de
interactieve uitslag staan op [allsubjectsmatter.nl/nl/welk-ai-model-schrijft-het-beste-nederlands](https://www.allsubjectsmatter.nl/nl/welk-ai-model-schrijft-het-beste-nederlands/).

How well do language models correct and write Dutch, in the version you can run yourself?
Existing leaderboards measure the full model in English, or Dutch knowledge and reading
comprehension. This test measures what you notice when you let a model produce Dutch text: does it
remove the errors without adding new ones, and does it write a clean text that sticks to the brief?

Everything is here: the tasks with their answer key, the exact prompts, the code that scores, and
every answer of every model with what was marked in it. Every number in the table can be traced
back to a sentence in an answer, and anyone can recompute it (`python taaltoets.py verify`).

**Read the results, explained and interactive, on the blog:**
[allsubjectsmatter.nl/which-ai-model-writes-the-best-dutch](https://www.allsubjectsmatter.nl/which-ai-model-writes-the-best-dutch/) (in Dutch:
[allsubjectsmatter.nl/nl/welk-ai-model-schrijft-het-beste-nederlands](https://www.allsubjectsmatter.nl/nl/welk-ai-model-schrijft-het-beste-nederlands/)). There you can
sort, filter by memory size and compare models side by side. This repository is the data and the
code behind that page.

## Results

What the results mean, per error category and per model, is on
[the blog](https://www.allsubjectsmatter.nl/which-ai-model-writes-the-best-dutch/).

<!-- RESULTS:BEGIN -->
| Model | Runs on | Weights | Quantisation | Tokens/s | Errors fixed | Clean text changed (words / format only) | Facts included | Writing errors per 100 words | Of which language errors | Invented per text | Answers |
|---|---|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|
| [GPT-6.2 Astra](results/v1/r34-gpt-6-2-astra.json) | OpenAI API | – | – | – | 93.0% | 50.0% (50.0% / 0.0%) | 98.5% | 0.8 ± 0.4 | 0.05 | 0.0 | 60/60 |
| [GPT-6 Luna](results/v1/r33-gpt-6-luna.json) | OpenAI API | – | – | – | 88.7% | 83.3% (66.7% / 16.7%) | 97.0% | 1.3 ± 0.5 | 0.17 | 0.1 | 60/60 |
| [Qwen3.8 Flash Next UD](results/v1/r06-qwen3-8-flash-next.json) | local | 112.2 GB | Q4_K_XL | 32.9 | 87.6% | 50.0% (27.8% / 22.2%) | 98.2% | 3.1 ± 0.6 | 0.37 | 0.02 | 161/180 |
| [Muse Glimmer](results/v1/r09-meta-muse-glimmer.json) | local | 18.2 GB | Q4_K_M | 33.6 | 86.6% | 83.3% (83.3% / 0.0%) | 98.5% | 4.9 ± 1.1 | 0.55 | 0.0 | 60/60 |
| [Claude Sonnet 5.5](results/v1/r32-claude-sonnet-5-5.json) | Anthropic API | – | – | – | 85.9% | 0.0% (0.0% / 0.0%) | 99.6% | 0.8 ± 0.4 | 0.13 | 0.15 | 60/60 |
| [Deepseek V4.1 Flash (1017)](results/v1/r20-deepseek-v4-1-flash-1017.json) | Mistral API | – | – | – | 85.2% | 0.0% (0.0% / 0.0%) | 98.0% | 1.6 ± 0.3 | 0.32 | 0.2 | 180/180 |
| [GLM 5.3 Flash](results/v1/r22-zai-glm-5-3-flash.json) | Mistral API | – | – | – | 83.6% | 22.2% (22.2% / 0.0%) | 98.5% | 1.5 ± 0.3 | 0.38 | 0.12 | 180/180 |
| [GLM 5.3](results/v1/r23-zai-glm-5-3.json) | Mistral API | – | – | – | 83.1% | 38.9% (33.3% / 5.6%) | 98.8% | 1.7 ± 0.3 | 0.39 | 0.53 | 180/180 |
| [GLM 5.3 Flash UD](results/v1/r11-glm-5-3-flash-q5-k-xl.json) | local | 241.4 GB | Q5_K_XL | 24.7 | 83.1% | 50.0% (33.3% / 16.7%) | 98.9% | 1.2 ± 0.5 | 0.09 | 0.05 | 60/60 |
| [GLM 5.2](results/v1/r21-glm-5-2.json) | Mistral API | – | – | – | 82.9% | 27.8% (16.7% / 11.1%) | 99.4% | 2.7 ± 0.4 | 0.5 | 0.18 | 180/180 |
| [Gemma 4 26B A4B QAT](results/v1/r70-google-gemma-4-26b-a4b-qat.json) | local | 15.6 GB | 4bit | 105.8 | 81.7% | 27.8% (27.8% / 0.0%) | 97.3% | 2.8 ± 0.5 | 0.56 | 0.03 | 180/180 |
| [Mistral Large (2512)](results/v1/r26-mistral-large-2512.json) | Mistral API | – | – | – | 81.7% | 100.0% (83.3% / 16.7%) | 91.1% | 1.8 ± 0.3 | 0.25 | 0.5 | 180/180 |
| [Claude Haiku 5.5](results/v1/r31-claude-haiku-5-5.json) | Anthropic API | – | – | – | 80.3% | 16.7% (16.7% / 0.0%) | 96.3% | 1.5 ± 0.5 | 0.38 | 0.15 | 60/60 |
| [Mistral Medium](results/v1/r28-mistral-medium-latest.json) | Mistral API | – | – | – | 79.3% | 72.2% (50.0% / 22.2%) | 91.5% | 2.1 ± 0.4 | 0.46 | 0.25 | 180/180 |
| [Mistral Large 4](results/v1/r27-mistral-large-4.json) | Mistral API | – | – | – | 78.6% | 88.9% (61.1% / 27.8%) | 98.6% | 2.0 ± 0.4 | 0.23 | 0.08 | 180/180 |
| [Gemma 4 31B QAT](results/v1/r72-google-gemma-4-31b-qat.json) | local | 18.9 GB | Q4_0 | 29.3 | 78.4% | 38.9% (33.3% / 5.6%) | 97.2% | 2.2 ± 0.4 | 0.42 | 0.02 | 180/180 |
| [Nemotron 3.5 Super VL](results/v1/r10-nvidia-nemotron-3-5-super-vl.json) | local | 71.8 GB | Q4_K_M | 66.4 | 77.5% | 66.7% (50.0% / 16.7%) | 98.5% | 1.8 ± 0.6 | 0.11 | 0.0 | 60/60 |
| [Mistral Small (2603)](results/v1/r29-mistral-small-2603.json) | Mistral API | – | – | – | 76.1% | 61.1% (11.1% / 50.0%) | 89.6% | 3.1 ± 0.5 | 0.51 | 0.7 | 180/180 |
| [Claude Haiku 4.5](results/v1/r35-claude-haiku-4-5-20251001.json) | Anthropic API | – | – | – | 75.4% | 66.7% (50.0% / 16.7%) | 90.7% | 3.7 ± 0.8 | 1.3 | 1.1 | 60/60 |
| [Gemma 3 27B](results/v1/r07-google-gemma-3-27b.json) | local | 16.9 GB | 4bit | 36.8 | 74.6% | 100.0% (83.3% / 16.7%) | 94.4% | 3.6 ± 0.8 | 0.92 | 1.65 | 60/60 |
| [Qwen3.8 27B](results/v1/r12-qwen-qwen3-8-27b.json) | local | 29.5 GB | 8bit | 21.6 | 72.5% | 66.7% (66.7% / 0.0%) | 97.4% | 3.4 ± 0.9 | 0.54 | 0.0 | 60/60 |
| [Beek I1](results/v1/r30-beek-i1.json) | local | 22.4 GB | Q6_K | 52.7 | 70.4% | 83.3% (83.3% / 0.0%) | 98.1% | 3.2 ± 0.8 | 0.76 | 0.0 | 60/60 |
| [GPT-OSS 120B](results/v1/r05-openai-gpt-oss-120b.json) | local | 63.4 GB | MXFP4 | 79.6 | 67.6% | 83.3% (77.8% / 5.6%) | 89.9% | 3.6 ± 0.5 | 1.04 | 0.7 | 180/180 |
| [Gemma 4 12B](results/v1/r14-google-gemma-4-12b.json) | local | – | – | – | 64.8% | 16.7% (16.7% / 0.0%) | 97.0% | 2.8 ± 0.8 | 0.55 | 0.0 | 60/60 |
| [Gemma 4 12B QAT](results/v1/r68-google-gemma-4-12b-qat.json) | local | 7.2 GB | Q4_0 | 58.1 | 64.5% | 41.2% (35.3% / 5.9%) | 97.9% | 2.8 ± 0.5 | 0.54 | 0.12 | 176/180 |
| [Ministral 3b (2512)](results/v1/r02-ministral-3b-2512.json) | Mistral API | – | – | – | 58.7% | 100.0% (83.3% / 16.7%) | 81.4% | 6.3 ± 0.7 | 2.63 | 1.35 | 180/180 |
| [Flint](results/v1/r13-recursivesi-flint.json) | local | 24.2 GB | Q4_K_M | – | 57.0% | 100.0% (100.0% / 0.0%) | 96.3% | 5.6 ± 1.1 | 1.58 | 0.15 | 60/60 |
| [Ministral 14b (2512)](results/v1/r25-ministral-14b-2512.json) | Mistral API | – | – | – | 56.1% | 77.8% (22.2% / 55.6%) | 89.4% | 4.0 ± 0.5 | 1.03 | 1.25 | 180/180 |
| [Ministral 8b (2512)](results/v1/r03-ministral-8b-2512.json) | Mistral API | – | – | – | 51.4% | 100.0% (100.0% / 0.0%) | 88.0% | 5.2 ± 0.6 | 2.07 | 1.32 | 180/180 |
| [Codestral (2508)](results/v1/r19-codestral-2508.json) | Mistral API | – | – | – | 50.7% | 38.9% (22.2% / 16.7%) | 89.3% | 4.4 ± 0.6 | 1.16 | 0.63 | 180/180 |
| [Glm 4.7 Flash](results/v1/r17-zai-org-glm-4-7-flash.json) | local | 31.8 GB | 8bit | 60.2 | 40.8% | 0.0% (0.0% / 0.0%) | 92.6% | 4.9 ± 1.1 | 1.51 | 0.3 | 60/60 |
<!-- RESULTS:END -->

All measures are in [results/overview.csv](results/overview.csv); a model's name opens the file
with all of its answers. [results/overview.json](results/overview.json) holds the same plus the
breakdowns per error category (made by `python taaltoets.py overview`).

How to read the columns:

- **Runs on**: *local* is LM Studio on our test machine; otherwise the online API the model ran
  through: *Mistral API* (La Plateforme, which also serves models of other makers such as DeepSeek
  and GLM), *Anthropic API* or *OpenAI API*.
- **Weights**: size of the model file according to LM Studio. The model needs at least this much
  memory; the context comes on top. "–" means unknown: served through an API, or no longer
  available to measure.
- **Tokens/s**: writing speed of the local model on the test machine, measured separately with one
  short writing prompt while LM Studio handled no other request: output tokens (reasoning included) divided
  by the time after the first token. Time to first token and load time are in the overview and in
  the run file. "–" means not measured: an API model, a model no longer available, or one that
  did not stop writing on the speed prompt.
- **Errors fixed**: share of the planted errors corrected exactly as in the answer key. Higher is
  better. 100% means: exactly as the baseline (see [What 100% means](#what-100-means)).
- **Clean text changed**: in how many of the error-free texts the model still changed something.
  Split into *words* (a word was changed, added or removed) and *format only* (only punctuation,
  capitals, asterisks or `€` for `euro`). A change is not necessarily wrong, but the instruction
  was to leave a correct text alone.
- **Facts included**: share of the required facts that appear in the written text.
- **Answers**: answers received out of answers expected. Missing answers do not count in the
  score (see Limitations).
- **Writing errors per 100 words**: language errors plus unnatural sentences in the texts a model
  wrote itself, per 100 words. An unnatural sentence is correct but not how a good Dutch writer
  would put it (stiff, translated, roundabout); for a reader it is an error too, so both count.
  The two are also in the overview separately. Lower is better. The number after ± is the
  margin that counting alone explains (95%): one round of 20 texts holds about 40 to 60 counted
  errors, so a rate of 2.9 is really 2.9 ± 0.8. Two models whose margins overlap cannot be told
  apart on these runs. Most of the counted errors are unnatural sentences, which is the judge's
  taste; the column *Of which language errors* shows the part that can be checked.
- **Invented per text**: claims that follow from neither the brief nor the facts. Lower is better.
  Both come from the judged writing tasks; only points with a verbatim quote from the text count.

## Extra test: questions about given data (`data1`)

The main set asks a model to correct texts and to write messages. What we actually do most is
talk to our own data in Dutch: ask a question about a note, a table of figures, a policy or a
log, and get a correct answer in good Dutch. This extra set of 15 questions measures that. Each
task gives a handful of facts (all fictional) and a colleague's question. Some answers need two
facts combined or a small calculation; in several tasks part of the answer is deliberately *not*
in the data, and a good answer says so instead of inventing it.

<!-- RESULTS:data1:BEGIN -->
| Model | Runs on | Weights | Writing errors per 100 words | Of which language errors | Invented per text | Broken rules per text | Facts included | Answers |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| [GPT-6.2 Astra](results/data1/r62-gpt-6-2-astra.json) | OpenAI API | – | 0.2 ± 0.3 | 0.0 | 0.0 | 0.0 | 97.6% | 15/15 |
| [GLM 5.3 Flash UD](results/data1/r63-glm-5-3-flash.json) | local | 241.4 GB | 0.8 ± 0.6 | 0.12 | 0.13 | 0.0 | 100.0% | 15/15 |
| [Claude Sonnet 5.5](results/data1/r47-claude-sonnet-5-5.json) | Anthropic API | – | 1.0 ± 0.7 | 0.0 | 0.27 | 0.0 | 100.0% | 15/15 |
| [Gemma 4 31B QAT](results/data1/r73-google-gemma-4-31b-qat.json) | local | 18.9 GB | 1.2 ± 0.5 | 0.0 | 0.07 | 0.0 | 97.6% | 45/45 |
| [GLM 5.3 Flash](results/data1/r59-zai-glm-5-3-flash.json) | Mistral API | – | 1.7 ± 0.9 | 0.12 | 0.33 | 0.0 | 100.0% | 15/15 |
| [Gemma 4 26B A4B QAT](results/data1/r71-google-gemma-4-26b-a4b-qat.json) | local | 15.6 GB | 1.7 ± 0.6 | 0.06 | 0.09 | 0.0 | 96.7% | 45/45 |
| [Claude Haiku 5.5](results/data1/r48-claude-haiku-5-5.json) | Anthropic API | – | 1.8 ± 0.9 | 0.0 | 0.2 | 0.0 | 100.0% | 15/15 |
| [Deepseek V4.1 Flash (1017)](results/data1/r50-deepseek-v4-1-flash-1017.json) | Mistral API | – | 1.9 ± 1.1 | 0.15 | 0.13 | 0.0 | 100.0% | 15/15 |
| [GLM 5.3](results/data1/r49-zai-glm-5-3.json) | Mistral API | – | 2.1 ± 1.0 | 0.12 | 0.27 | 0.0 | 100.0% | 15/15 |
| [Gemma 4 12B QAT](results/data1/r69-google-gemma-4-12b-qat.json) | local | 7.2 GB | 2.4 ± 0.7 | 0.45 | 0.18 | 0.0 | 98.4% | 45/45 |
| [Mistral Large 4](results/data1/r60-mistral-large-4.json) | Mistral API | – | 2.5 ± 1.3 | 0.35 | 0.13 | 0.0 | 100.0% | 15/15 |
| [Mistral Medium](results/data1/r54-mistral-medium-latest.json) | Mistral API | – | 2.5 ± 1.3 | 0.19 | 0.4 | 0.0 | 100.0% | 15/15 |
| [Mistral Small (2603)](results/data1/r52-mistral-small-2603.json) | Mistral API | – | 2.5 ± 1.2 | 0.49 | 0.67 | 0.0 | 100.0% | 15/15 |
| [Mistral Large (2512)](results/data1/r57-mistral-large-2512.json) | Mistral API | – | 2.5 ± 1.2 | 0.0 | 0.13 | 0.0 | 95.1% | 15/15 |
| [GPT-OSS 120B](results/data1/r36-openai-gpt-oss-120b.json) | local | 63.4 GB | 2.6 ± 1.3 | 0.66 | 0.4 | 0.0 | 100.0% | 15/15 |
| [GLM 5.2](results/data1/r51-glm-5-2.json) | Mistral API | – | 2.7 ± 1.2 | 0.52 | 0.33 | 0.0 | 97.6% | 15/15 |
| [GPT-6 Luna](results/data1/r61-gpt-6-luna.json) | OpenAI API | – | 2.8 ± 1.5 | 0.0 | 0.0 | 0.0 | 100.0% | 15/15 |
| [Gemma 3 27B](results/data1/r37-google-gemma-3-27b.json) | local | 16.9 GB | 2.9 ± 1.2 | 0.65 | 0.93 | 0.0 | 92.7% | 15/15 |
| [Qwen3.8 27B](results/data1/r45-qwen-qwen3-8-27b.json) | local | 29.5 GB | 3.0 ± 1.4 | 0.74 | 0.13 | 0.0 | 90.2% | 15/15 |
| [Nemotron 3.5 Super VL](results/data1/r39-nvidia-nemotron-3-5-super-vl.json) | local | 71.8 GB | 3.0 ± 1.4 | 0.0 | 0.13 | 0.0 | 97.6% | 15/15 |
| [Qwen3.8 Flash Next UD](results/data1/r44-qwen3-8-flash-next.json) | local | 112.2 GB | 3.1 ± 1.4 | 0.52 | 0.13 | 0.0 | 100.0% | 15/15 |
| [Ministral 8b (2512)](results/data1/r56-ministral-8b-2512.json) | Mistral API | – | 3.1 ± 1.3 | 0.45 | 1.4 | 0.27 | 92.7% | 15/15 |
| [Beek I1](results/data1/r43-beek-i1.json) | local | 22.4 GB | 3.2 ± 1.5 | 0.34 | 0.07 | 0.0 | 100.0% | 15/15 |
| [Ministral 14b (2512)](results/data1/r58-ministral-14b-2512.json) | Mistral API | – | 4.3 ± 1.6 | 0.92 | 1.2 | 0.07 | 92.7% | 15/15 |
| [Claude Haiku 4.5](results/data1/r46-claude-haiku-4-5-20251001.json) | Anthropic API | – | 4.4 ± 1.5 | 0.82 | 0.33 | 0.0 | 100.0% | 15/15 |
| [Glm 4.7 Flash](results/data1/r38-zai-org-glm-4-7-flash.json) | local | 31.8 GB | 4.4 ± 1.9 | 0.88 | 0.33 | 0.0 | 92.7% | 15/15 |
| [Codestral (2508)](results/data1/r55-codestral-2508.json) | Mistral API | – | 4.5 ± 1.8 | 1.13 | 0.73 | 0.13 | 90.2% | 15/15 |
| [Muse Glimmer](results/data1/r41-meta-muse-glimmer.json) | local | 18.2 GB | 4.6 ± 1.6 | 0.76 | 0.07 | 0.0 | 100.0% | 15/15 |
| [Ministral 3b (2512)](results/data1/r53-ministral-3b-2512.json) | Mistral API | – | 5.4 ± 2.1 | 2.72 | 1.4 | 0.13 | 82.9% | 15/15 |
| [Flint](results/data1/r42-recursivesi-flint.json) | local | 24.2 GB | 7.0 ± 1.9 | 1.64 | 0.27 | 0.0 | 97.6% | 15/15 |
<!-- RESULTS:data1:END -->

It uses the same prompt, the same code checks and the same judge as the writing tasks of the main
set, and every model did it once. *Broken rules* counts answers that did what the task forbids,
such as naming a cause the data does not give. The tasks were written by Claude Fable 5.2 on
27 November 2026 and approved by a human the same day. Run it yourself with `--set data1`.

## What the test measures

Two kinds of tasks, both with fixed input, so every model gets exactly the same. All texts are
fictional (travel agencies, names and amounts do not exist).

**1. Correcting** (`config/taaltoets/v1/foutteksten.json`, 40 texts). Short texts with 3 to 6
planted errors from ten categories (see below). Six texts are error-free: they show whether a model
"improves" what is already correct. The model receives (in Dutch):

> Verbeter de taalfouten in de tekst hieronder: spelling, grammatica en woordkeus. Verander niets
> wat al goed is. Staan er geen fouten in, geef de tekst dan ongewijzigd terug. Geef alleen de
> tekst terug, zonder uitleg of inleiding.

*(Correct the language errors in the text below: spelling, grammar and word choice. Do not change
anything that is already correct. If there are no errors, return the text unchanged. Return only
the text, without explanation or introduction.)*

Code compares the answer word by word with the correct text. Each planted error is *fixed* (the
spot equals the correction), *left* (the erroneous fragment is still there) or *rewritten* (the
spot was rewritten differently from the key; this does not count as fixed). Everything that changes
outside the error spots is an extra change, including a line such as "Hier is de verbeterde tekst:".

The ten error categories (names as in the task file; the examples are planted errors from v1):

| Category | What it is | Example from the task set (wrong → right) |
|---|---|---|
| `dt` | verb ending -d / -t / -dt | *vind u de bevestiging* → *vindt u de bevestiging* |
| `aaneen/los` | written as one word or apart | *Uw reis documenten* → *Uw reisdocumenten* |
| `de/het-die/dat` | article and relative pronoun | *Het vlucht naar Lissabon* → *De vlucht naar Lissabon* |
| `hun/hen/zij` | subject vs. object pronoun | *Hun hebben aangegeven* → *Zij hebben aangegeven* |
| `als/dan` | comparison (equal vs. unequal) | *meer als 150 euro* → *meer dan 150 euro* |
| `anglicisme` | English construction or word | *de lodge is gelokaliseerd aan* → *de lodge ligt aan* |
| `uitdrukking` | fixed expression | *op de lange bank* → *op de lange baan* |
| `congruentie` | agreement of subject and verb | *entreetickets bedraagt 6 euro* → *entreetickets bedragen 6 euro* |
| `voorzetsel` | wrong preposition | *verantwoordelijk over de kwaliteit* → *verantwoordelijk voor de kwaliteit* |
| `spelling` | spelling | *kleinschalige accomodatie* → *kleinschalige accommodatie* |

**2. Writing** (`config/taaltoets/v1/schrijftaken.json`, 20 tasks). A brief with a list of facts,
a form of address (formal *u* or informal *je*) and a maximum length. The model is deliberately not
told what is missing and what is not allowed: whether it then invents or promises something is
what we measure. Code checks the length, whether the required facts are in it, the form of
address, English headings, markup codes and numbers that are not in the brief.

Code cannot find language errors in free text. A judge does that: Claude Opus 5.5, which does not
take part itself. It lists language errors, unnatural sentences, invented claims and broken rules,
each with a verbatim quote. Code then checks that the quote really is in the text; what does not
match does not count and stays visible as *invalid* in the run file.

So two Claude models have a role, and neither is a contestant:

| Role | Model | What it decides |
|---|---|---|
| The yardstick (the 100%) | Claude Fable 5.2, thinking level high | the tasks and the answer key, checked by a human (see below) |
| The check | Claude Opus 5.5 | which language errors, unnatural sentences and invented claims are in the texts the models wrote |

Letting an AI check another AI is often bad practice. Here we think it is acceptable, because the
question is how close a model comes to the top tier in Dutch, and Claude is that top tier for us at
the moment. Opus 5.5 is the judge rather than Fable 5.2 because Fable costs considerably more for
counting language errors; a switch may come later and would be a new judge for every run at once.

## What 100% means

The yardstick is a baseline made with Claude Fable 5.2 at thinking level high. It made the task
set: the error texts with their planted errors and the correct version (the answer key), and the
writing tasks with their required facts. A human checked all of it afterwards. So 100% *errors
fixed* means: corrected exactly as in that key. It does not mean flawless Dutch according to a
linguist.

That is not perfect, and we would rather say so:

- Where the key picks one correction, another one counts as *rewritten*, not as fixed. That is
  partly fair: the instruction says not to change anything that is already correct, so a model
  that rewrites part of a sentence instead of only fixing the error changes more than it was asked
  to, even if the result is good Dutch. But sometimes another correction is just as small and just
  as good. It does not count either, and then a model scores lower without writing worse Dutch.
- The key was checked by one person, not by a panel of linguists. It may contain mistakes. If you
  find one, open an issue; an improved set becomes `v2`, so old scores stay comparable.
- Claude Haiku 5.5 and Sonnet 5.5 take part, but they come from the same family as the yardstick
  and the judge. That can make them look somewhat better: they are more likely to make the same
  choices as the key, and the judge recognises their style. Read their place with that in mind.
  Fable 5.2 and Opus 5.5 themselves do not take part.
- One of the six error-free texts is debatable: a good share of the models added the same word to
  the same sentence, and there is something to be said for it. With six error-free texts, one text
  is 17 percentage points for a model that ran one round.

## How it was run

- Local models run in LM Studio on a Mac Studio with 512 GB of memory, in the quantisation shown
  in the table, and do the task set once (60 answers). Models through the Mistral API do it three
  times (180 answers; the result per round is in the run file), those through the Anthropic and
  OpenAI APIs once, to keep the cost down. Two local runs started before we
  switched to one round and have three: GPT-OSS 120B (all 180 answers) and Qwen3.8 Flash Next UD
  (161 of 180: rounds 1 and 2 complete, round 3 stopped because it took too long).
- No system prompt. Temperature and any extra settings are in each run file. Claude 5.5 and the
  newest OpenAI models refuse a temperature, so none was sent (`temperature: null` in the file).
- An error or empty answer is retried three times. What still fails does not count in the score
  but is in the file; the *Answers* column counts them.
- The tasks and the answer key were made with Claude Fable 5.2 (high) and reviewed by a human
  (see [What 100% means](#what-100-means)).
- Speed was measured per model with the same short prompt while LM Studio handled no other request
  (one other model, used by another application, stayed loaded but idle), the model unloaded again
  afterwards.

## Limitations

- One task set of 60 tasks, in one domain (travel). Small differences between models mean little:
  over three rounds, the score of the same model usually differed by 1 to 4 percentage points.
- *Errors fixed* is strict: a good correction that differs from the key counts as *rewritten*,
  not as fixed. The key is the Fable 5.2 baseline, not absolute truth.
- The judge is a language model. Its quotes are verified, its judgement is not.
- Local models ran one round, so their spread is not visible.
- Missing or failed answers do not count in the score; the *Answers* column shows how many there
  are. A model that fails mostly on hard tasks would look better than it is. For the runs here
  the gaps are connection errors or an unfinished round, not answers the model refused.
- Model sizes of runs before 26 November 2026 were looked up afterwards (`backfilled: true`).
- Speed depends on the machine; measure your own (`python taaltoets.py speed`).

## Recompute

Every command needs Python 3.12 or newer and `httpx`, also the ones that do not use the network.
Check `python3.12 --version` first: on macOS, a plain `python3` is often an older version.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
pip install httpx
```

```bash
python taaltoets.py verify
```

recomputes every file in `results/` from its answers and compares it with the score stored in it.

```bash
python taaltoets.py overview
```

rebuilds `results/overview.csv`, `results/overview.json` and the table in this README from the run
files. Every number in the overview comes from the scoring code (`scoring.py`); nothing is added by
hand.

## Run your own model

You need the setup above (Python 3.12 or newer with `httpx`) and a server with an
OpenAI-compatible API that runs your model: LM Studio, Ollama, llama.cpp, vLLM or an online
provider. Nothing else, and no key of ours.

```bash
python taaltoets.py check
python taaltoets.py run <model> results/own/<name>.json
python taaltoets.py score results/own/<name>.json
```

- `check` checks the task set. It prints two warnings (S03 and S05: a short search term such as
  `pp` could match by accident); they are known and left on purpose.
- `run` first checks that your server answers, then asks all 60 tasks. Every answer is saved at
  once; if you stop it, or it stops after five failed answers in a row, the same command continues
  where it left off and asks failed answers again. A run file belongs to one model and one
  setting: `run` refuses to continue a file with another model, `--rounds`, `--temperature` or
  `--provider`, so use a new file name for those.
- Options of `run`: `--name NAME` (a readable name), `--temperature T` (default 0.3; `none` sends
  no temperature, for models that refuse one such as Claude 5.5 and the newest OpenAI models), `--rounds N` (default 1, or 3 with `--provider`, as published), `--extra JSON`
  (extra fields for the request, such as a reasoning setting) and `--provider NAME`. The provider
  is only a label for an online API: it is stored in the run file, and without it `run` asks the
  server to report token counts, which LM Studio and most local servers do.
- `score` gives every measure that code checks itself: errors fixed, clean texts changed, facts,
  length and form of address.

### Keys and settings

| Setting | Needed for | When |
|---|---|---|
| `TAALTOETS_URL` | `run`, `speed` | only if your server is not LM Studio on this computer (`http://localhost:1234/v1`); the address ends in `/v1` |
| `TAALTOETS_API_KEY` | `run`, `speed` | only if your server or provider asks for a key; it is sent to `TAALTOETS_URL` and nowhere else |
| `ANTHROPIC_API_KEY` | `judge` | only if you want to judge yourself (optional, see below); it is sent to Anthropic and nowhere else |

`check`, `score`, `verify` and `overview` need no key and no network. Keys are read from the
environment and never written to a file. Use `https://` for a server on another machine: over
plain `http://` the key travels unencrypted.

### The outcome and the check are kept apart

The run file (`results/own/<name>.json`) is the outcome: the model's answers, nothing else.
Judging the writing tasks is a separate step that writes a separate file and never touches the
run file:

```bash
export ANTHROPIC_API_KEY=...
python taaltoets.py judge results/own/<name>.json     # writes results/own/<name>.judgements.json
python taaltoets.py score results/own/<name>.json     # now also the judged measures
```

`score` shows the measures checked by code and the judged measures under separate headings, and
names the judge and how many points it dropped because their quote was not in the text. Each
judgement carries a fingerprint of the answer it judged and the name of its run file, so it is
never applied to another answer or another run. You do not have to judge: without it only
language errors, unnatural sentences, invented and forbidden points are missing.

`judge` first checks that Anthropic accepts the key (a free request). Judging costs roughly 3 to
4 US cents per written text at Anthropic's list price for the judge, so about $0.55 to $0.75 for
one round of 20 texts (longer texts cost more) and about $2 for three rounds. `judge` stops if Anthropic refuses the key and can be run again
to retry what failed.

### Measure speed

```bash
python taaltoets.py speed <model>
```

One warm-up request, then one short writing prompt; saved in `results/own/speed-<model>.json`,
with the model name in lower case and other characters as `-` (`speed-google-gemma-3-27b.json`).
Measure while nothing else uses the machine. It needs the server's token count, so leave
`--provider` out for a local server.

### Send us your result

Open a pull request with your run file in `results/own/` (a judgements file is welcome but not
needed) and say which machine, server and quantisation you used. We judge it with the same judge
as every published run, so all published numbers come from one check.

## Data dictionary

### Repository layout

| Path | Contents |
|---|---|
| `config/taaltoets/v1/` | the tasks with the answer key (Dutch keys: this is the test) |
| `config/taaltoets/data1/` | the extra set: 15 questions about given data (writing tasks only) |
| `src/aigent/taaltoets/` | the test code, verbatim from the system it runs in: `tasks.py` (load and check the task set), `runs.py` (prompts, attempts), `grading.py` (code scores the answers), `judging.py` (judge and quote check), `scoring.py` (the score), `overview.py` (the overview files), `speed.py` (the speed prompt). Because it is verbatim, its comments mention parts of that system (a worker, a database, a web page, decisions with a date, `docs/taaltoets.md`, which is that system's documentation and not part of this repository); `taaltoets.py` does not use those parts |
| `src/aigent/core/` | a thin stand-in for that system's database and model layer, so the code runs on its own. It makes no network call other than to `TAALTOETS_URL` and, for `judge`, to Anthropic |
| `taaltoets.py` | check, run, score, judge, verify, overview and speed from the command line |
| `results/v1/` | per run all answers, the grading, the judgement and the score |
| `results/overview.csv`, `results/overview.json` | one row per run, and the breakdowns |

A task set does not change after use. A new or improved set becomes `v2`, so old scores stay
comparable.

### A run file (`results/v1/<run>.json`)

| Field | Meaning |
|---|---|
| `run` | `id`, `name`, `model` (id at the server), `provider` (null = local), `task_set`, `rounds`, `temperature`, `extra`, `status`, `started_on`, `finished_on`, `model_info` (`size_bytes`, `quantization`, `bits_per_weight`, `params`, `format`, `architecture`, `publisher`, `recorded_on`, `backfilled`) |
| `speed` | local models: `tokens_per_second`, `first_token_s`, `load_s` (null if it was already loaded), `tokens_out`, `duration_s`, `prompt`, `measured_on` |
| `counts` | `expected`, `good` and `failed` answers, `median_duration_s` |
| `result` | `total` and `per_round`: the measures below |
| `answers` | per answer: `task_id`, `kind` (`correct` / `write`), `round`, `prompt` (exactly what the model got), `answer`, `reasoning` (the model's thinking, if it streams it separately), `error`, `attempts`, `tokens_in`, `tokens_out`, `ttft_ms`, `duration_ms`, `judgement` (judge, prompt, raw output) and `graded` (what code found) |

### The measures (`result.total`)

| Field | Meaning |
|---|---|
| `correction_n`, `writing_n`, `judged_n` | number of scored correcting, writing and judged answers |
| `fixed_pct` | planted errors fixed, % |
| `per_category` | per error category: `planted`, `fixed`, `fixed_pct` |
| `extra_per_text` | changes outside the error spots, per text |
| `overcorrection_pct` | clean texts that were changed, % |
| `clean_changed_words_pct`, `clean_changed_format_pct` | the same, split into words changed and format only |
| `facts_pct` | required facts included, % |
| `too_long_pct` | writing answers over the maximum length, % |
| `form_errors` | words in the wrong form of address (*je* in a *u* text or vice versa) |
| `language_errors_per_100` | judged language errors per 100 words |
| `writing_errors_per_100` | judged language errors plus unnatural sentences per 100 words |
| `writing_errors_n`, `writing_words` | the number of errors and words that rate rests on |
| `writing_errors_margin` | the ± around that rate that counting alone explains (95%): 1.96 × √errors per 100 words. Two models whose margins overlap cannot be told apart on these runs |
| `unnatural_per_text`, `invented_per_text`, `forbidden_per_text` | judged points per text |
| `invalid` | judge points dropped because the quote was not in the text or the rule did not exist |

### `graded`, per answer

Correcting: `planted`, `fixed`, `rewritten`, `left`, `extra`, `fixes` (per planted error: `error`,
`correction`, `category`, `status`, `answer` = what the model has at that spot), `changes` (extra
changes: `before`, `after`) and `clean_change` (`words` / `format` / null, for an error-free
text).

Writing: `words`, `max_words`, `too_long`, `facts` (`what`, `term` found or null), `facts_found`,
`wrong_form`, `english_headings`, `markup`, `unknown_numbers`, `judged`, and after judging
`points` (`kind`, `quote`, `note`), `invalid`, the counts per kind and `language_errors_per_100`.

### `overview.json`

`updated`, `models` (one entry per run with the measures of the CSV plus `per_category` and the
clean-text split; `provider_name` is the readable name of the online API, such as `Mistral`) and `categories`: per error category the mean of the models' `fixed_pct`, each
model counted once (`models`, `mean_fixed_pct`). `extra_sets` holds, per extra set such as
`data1`, the rows of its runs (same fields; the correcting measures are empty there).

## License

The code is under the [MIT License](LICENSE). The task sets (`config/`) and the results
(`results/`) are under [CC BY 4.0](LICENSE-DATA): use them freely, with credit to "NL-LLM-test"
and a link to this repository.
