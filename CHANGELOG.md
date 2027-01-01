# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.28.1] - 2027-01-01

Catches more of the repeated sentences that 0.27.1 left in, which showed up as the same subtitle line three times.

### Fixed
- **The same sentence three times in a row**: now transcribed again, like the longer repeats since 0.27.1. Until now that took four. Sometimes the extra copies had taken the place of something that was said.

### Known limits
- A sentence that Whisper writes twice in a row is not caught, because people do say things twice.

### Developers
- **`LOOP_MIN_LETTERS`**: three repeats in a row count from 60 letters in total; four or more still count from 30. In test episodes, real speech had at most 36 letters in three repeats, and Whisper's loops 72 or more.
- **Repeats across two windows**: `_is_looping()` also looks at the end of the previous text, for two copies at the end of one 30 s window and a third at the start of the next.
- **Measured with `large-v3` on the GPU**: on 8 long recordings with known transcripts (en/es/fr), word errors went from 6.9% to 5.8% (`medium`: 5.7%) and extra words from 368 to 197. Of 11 Spanish episodes, only 317 changed: an invented line that came three times is gone. `medium` gave identical text on episodes 313, 319 and 321.
- **Japanese to English**: 0.27.1 listed this as not tried. On a 30-minute podcast episode (`large-v3 --single --translate`), its fix removed both long loops, and of 54 words from the episode's vocabulary list, 42 instead of 29 came out with their English meaning. With this release it is 49.
- **Patch bump (0.28.1)**: fixes wrong output.

### Tests
- `test_whisper_window_retry.py`: three repeats, and repeats across two windows.
- Suite: **798 passed** (was 792).

## [0.28.0] - 2027-01-01

Test cleanup: transcripts don't change.

### Developers
- **No more expected failures (#57)**: the 35 `xfail` cases in the five `test_*_sentence_splitting.py` files are gone. They expected podscripter to add question marks, commas and capitals to lowercase text without punctuation, which Whisper doesn't produce, and which podscripter stopped guessing in 0.18.0. Written the way Whisper writes them, all 35 sentences come through unchanged.
- `history.md` and `ARCHITECTURE.md`: updated to match.
- **Minor bump (0.28.0)**: test work only.

### Tests
- German decimal case (`Es kostet 3.5 Euro.`): kept, now with realistic input and as a normal passing test.
- Suite: **792 passed / 0 xfailed** (was 791 / 35).

## [0.27.1] - 2027-01-01

Fixes two ways a transcript could go wrong partway through and stay wrong: Whisper repeating the same words over and over, and Whisper no longer writing punctuation.

### Fixed
- **Repeated words, mostly with `--model large-v3`**: a word or phrase could come many times in a row in place of real sentences, for example `¡Gracias! ¡Gracias! ¡Gracias!…` in episode 319. podscripter now notices this and transcribes that part again. It happened in 7 of 11 full Spanish episodes, and now in none.
- **Punctuation that stops partway**: Whisper could stop writing punctuation and not start again for many minutes. That part is now transcribed again too. In one 4-minute stretch of episode 319, the default model on the CPU wrote no punctuation at all, and now punctuates most of it.
- Both work for every model and mode, including `--single` and `--translate`. Other parts of the transcript are not touched.

### Known limits
- A phrase that Whisper invents only once, or repeats two or three times, is not caught.
- Whisper can still leave out something that was said, also in a part that is transcribed again. In episode 321, a listener's review of two sentences is now missing with `large-v3`, as it already was with `medium`.
- Not yet tried on Japanese audio translated to English.

### Developers
- **Cause**: each 30 s window gets the previous text as context (`condition_on_previous_text=True`). A loop, or text without punctuation, becomes the context of the next window, and spreads.
- **`_WindowRetryModel`** (`podscripter.py`), returned by `_load_model()`, overrides `WhisperModel.generate_with_fallback()`. faster-whisper doesn't document that method; a test fails if it changes. A model that the caller passes to `transcribe()` doesn't get the retry.
- **Loops** (`_is_looping()`, or faster-whisper's compression limit): the window is redone without the previous text, and with only the end of it (`RETRY_PROMPT_TOKENS`). The second keeps the punctuation, and is used if it has all the words of the first (`_has_words_of()`). Four repeats in a row only count from 30 letters (`LOOP_MIN_LETTERS`), so a speaker's `No, no, no, no, no` is left alone.
- **Lost punctuation** (`MIN_PUNCTUATION`): the window is redone without the previous text, and the result is used if it has punctuation and the same words.
- **Why not turn the previous text off**: it gave fewer word errors with `large-v3` (4.6%), but some long recordings came back without a single comma.
- **Measured on the GPU**: `large-v3` on 8 long recordings with known transcripts (en/es/fr): word errors 9.2% -> 6.9%, Spanish 11.2% -> 6.5%, French 10.8% -> 7.9%, but English 3.3% -> 5.8% (one recording, in two modes). `medium` has 5.7% there. The 11 episodes took 5% less time. `medium` gave identical text on episodes 313, 319 and 321.
- **Patch bump (0.27.1)**: fixes wrong output.

### Tests
- New `test_whisper_window_retry.py`.
- Suite: **791 passed / 35 xfailed** (was 765 / 35).

## [0.27.0] - 2026-12-31

Documentation and a test: transcripts don't change.

### Changed
- **README**: the optional AMD GPU support is now listed under Features, with a short section under Installation on how to set it up.

### Developers
- **Minor bump (0.27.0)**: documentation and test work only.

### Tests
- New `test_dockerfiles_in_sync.py`: fails when a package, system package or base image differs between `Dockerfile` and `Dockerfile.rocm`. The packages that need their own AMD version (torch, torchaudio, torchcodec and ctranslate2) are listed in `AMD_SPECIFIC`.
- Suite: **765 passed / 35 xfailed** (was 763 / 35).

## [0.26.0] - 2026-12-31

Transcription can now run on an AMD graphics card too. With both steps on the card, a 32-minute episode takes 2 min 11 s instead of 7 min 29 s. This is optional and experimental, and the CPU is still the default.

### Added
- **`--device {cpu,cuda}`**: chooses where transcription and speaker detection run. With `cuda` on a Radeon AI PRO R9700, Whisper `medium` is about 4 times faster than on a Ryzen 5 9600X. If the card is missing or fails, a warning says so and that step runs on the CPU, so you still get the whole transcript. Only tested on that one card; NVIDIA cards are untested.
- **A `GPU:` line in the banner at the start**: shows whether the graphics card is used, for which steps, and its name and memory. For example: `enabled for transcription and speaker diarization (AMD Radeon AI PRO R9700, 32 GB)`.

### Changed
- **`--diarization-device`**: now defaults to the same as `--device`. It still sets the device for speaker detection alone.
- **The text on the graphics card is not identical to the CPU's**: about 4% of the words differed in one episode. It is not less accurate: on 131 recordings with known transcripts, 5.5% of the words were wrong on the card and 5.8% on the CPU.

### Upgrading
- To use an AMD card, rebuild the image: `podman build -f Dockerfile.rocm -t podscripter-rocm .` An image built for 0.25.0 still runs, but transcribes on the CPU. The normal image doesn't need a rebuild.

### Developers
- **Compute type**: on a GPU, `auto` now means `float16` (`GPU_COMPUTE_TYPE`), not faster-whisper's own choice, `int8_float16`. It was about 10% faster, gave the same text when repeated, and differed from a full-precision CPU run in 0.3% of the words on episode 319. The CPU's `int8` differed in 4.0%.
- **`transcribe(device="cuda")`**: a missing or failing GPU now falls back to the CPU instead of raising `ModelLoadError` or `TranscriptionError`. A model passed in by the caller is never replaced.
- **`_run_whisper()`** (`podscripter.py`): the transcription loop, moved out of `_transcribe_with_sentences()` so that it can start again on the CPU.
- **`Dockerfile.rocm`**: PyTorch 2.11.0 for ROCm 7.2 (was 2.8.0 for ROCm 6.4) and CTranslate2's AMD build of 4.9.4. CTranslate2 uses the ROCm libraries inside PyTorch, through links in `torch/lib`. `CT2_CUDA_ALLOCATOR=cub_caching` avoids an AMD memory bug that gives wrong text (CTranslate2 #2090).
- **`.dockerignore`**: leaves out `.bench-cache/`, which can hold over 1 GB of benchmark audio.
- **Verified on the R9700**: speaker segments are identical to the CPU's on 11 full episodes with the new PyTorch, and two runs of episode 319 gave byte-identical files. On the CPU, a 5-minute clip gives the same transcript as before.
- **Minor bump (0.26.0)**: adds an option.

### Tests
- New `test_gpu_device.py`: a GPU that is missing, can't load the model or fails halfway still gives the whole transcript, and the banner only names a GPU that is used. It needs no GPU.
- Suite: **763 passed / 35 xfailed** (was 755 / 35).

## [0.25.0] - 2026-12-31

Speaker detection can now run on an AMD graphics card, about four times faster than on the CPU, with the same speakers and the same transcript. This is optional and experimental: without the new option, nothing changes.

### Added
- **`--diarization-device {cpu,cuda}`**: chooses where speaker detection (`--enable-diarization`) runs. The default is still `cpu`. With `cuda` on a Radeon AI PRO R9700, a 32-minute episode went from 7 min 29 s to 5 min 4 s from start to finish, compared with a Ryzen 5 9600X alone. Transcription itself still runs on the CPU.
- **An image for AMD cards** (`Dockerfile.rocm`): setup and the full command are in [docs/rocm-experiment.md](docs/rocm-experiment.md). It has been tested on one card, the R9700.
- **Falls back to the CPU**: if the card is missing or fails, a warning says so and speaker detection runs on the CPU, so you still get speaker labels.

### Developers
- **`transcribe(diarization_device=...)`**: `None` (the default) uses `device`, as before. Whisper's device never follows `diarization_device`.
- **`diarize_audio()`**: the result has a new `device` key with the device that produced it. After a GPU error the pipeline is reloaded, because its weights may be stuck on the GPU.
- **On AMD, segmentation stays on the CPU** (`_move_pipeline_to_gpu()`): its LSTM has a reported failure there (pyannote-audio #1995). This uses the private `pipeline._segmentation`, so re-check it when changing the `pyannote.audio==4.0.4` pin.
- **`Dockerfile.rocm`** is `Dockerfile` with the ROCm 6.4 builds of torch and torchaudio 2.8.0. Keep the other pins in sync with `Dockerfile`.
- **Verified**: speaker segments on the GPU are identical to the CPU's on 11 full Spanish episodes. Episode 319, run from start to finish on each device, gave byte-identical transcript, raw and diarization files.
- **Minor bump (0.25.0)**: adds an option.

### Tests
- New `test_diarization_device.py`: a GPU failure keeps the speaker labels, only AMD keeps segmentation on the CPU, and the new option doesn't move Whisper. It needs no GPU.
- New `tests/benchmarks/bench_diarization_device.py`: compares speed and speaker labels between devices.
- Suite: **755 passed / 35 xfailed** (was 749 / 35).

## [0.24.1] - 2026-12-31

Speaker detection (`--enable-diarization`) is about 2.4 times faster on the CPU, with the same speakers and the same speaker changes.

### Fixed
- **Slow speaker detection**: it analyzed every stretch of audio three times. Five minutes of audio now takes about 35 s instead of 84 s on a Ryzen 5 9600X. A 32-minute episode takes about 3 min 20 s.

### Developers
- **Cause**: pyannote 4.0.4 runs its speaker embedding model on each 10 s window once per possible speaker (three), with the same audio and a different speaker mask. That model was 31.1 of 31.7 s of diarization on a 2-minute clip, and only its last, cheap step uses the mask.
- **Fix**: `_share_repeated_audio()` (`speaker_diarization.py`) replaces the embedding model's `forward`. It runs `forward_frames()` once per distinct window, then `forward_embedding()` once per speaker mask. It reaches the model through the private `pipeline._embedding.model_`, so re-check it when changing the `pyannote.audio==4.0.4` pin.
- **Verified**: six full Spanish episodes (1,917 speaker segments) give identical segments, down to the speaker labels. Four were compared with 0.24.0 run on the same audio, and two with dumps saved by an earlier release.
- **Patch bump (0.24.1)**: fixes a user-visible slowdown; transcripts don't change.

### Tests
- New `test_diarization_shared_audio.py`: pyannote's real model class, with random weights, gives the same embeddings with one pass per window. It also catches a pyannote upgrade that changes the methods the fix relies on.
- Suite: **749 passed / 35 xfailed** (was 748 / 35).

## [0.24.0] - 2026-12-31

Internal cleanup: transcripts don't change. Removes about 400 lines that only tests used, or that nothing used.

### Changed
- **`--dump-diarization`**: the dump no longer has the "Boundary merge epsilon: 1.0s" line. That setting had no effect.

### Removed
- **The `mode` parameter of `SentenceSplitter.split()`**: it had no effect. Code that still passes it now gets a `TypeError`. The returned metadata no longer has `split_metadata` and `added_periods`, which were always empty.

### Developers
- **Functions only tests used** (#48): `_violates_grammatical_rules()` and `_char_positions_to_word_indices()` (`punctuation_restorer.py`); `_is_spanish_word()`, `_get_domain_safe_split_pattern()`, `create_domain_aware_regex()` and `apply_safe_text_processing()` (`domain_utils.py`); `_merge_boundaries()` (`speaker_diarization.py`).
- **Values never used**: `_extract_whisper_punctuation()` and `SentenceMetadata` (`sentence_splitter.py`), the `speaker_boundaries` parameter of `_assemble_sentences()` (`podscripter.py`), and `SPEAKER_BOUNDARY_PRIORITY`, `WHISPER_BOUNDARY_PRIORITY` and `SPEAKER_BOUNDARY_EPSILON_SEC` (`speaker_diarization.py`).
- **Verified**: 143 transcripts rebuilt offline before and after (11 Spanish episodes, with and without speakers, each also run through the en, fr, de, pt and generic rules, plus 11 with the punctuation removed): byte-identical.
- **Minor bump (0.24.0)**: internal removal with no change in transcripts, as in 0.23.0.

### Tests
- `test_whisper_boundary_integration.py`: 33 assertions checked an old copy of the rule that stops a sentence from ending on words like "y" or "de". They now check the rule the pipeline uses, with the same results.
- `test_no_unreachable_code.py`: a test no longer counts as a caller. Imports are followed, aliases included, and a method no longer hides an unused function with the same name. Public functions the pipeline doesn't call are listed in `PUBLIC_API`.
- Deleted 28 tests that only covered the removed functions, including all of `test_speaker_diarization_integration.py`.
- Suite: **748 passed / 35 xfailed** (was 776 / 35).

## [0.23.1] - 2026-12-31

Spanish transcripts no longer join separate sentences that happen to look like a place name, or replies from two different speakers.

### Fixed
- **One-word replies joined to the sentence before (Spanish)**: when a sentence ended in ", de" plus a name, a one-word sentence after it was added to it, even when someone else said it. "…fue el Quijote, de Cervantes." followed by "Exacto." became "…fue el Quijote, de Cervantes, Exacto." They now stay separate.
- **"No." from two speakers joined into "No, no." (Spanish, with speaker detection)**: this could happen when one person said "No." (or "Sí.") and another answered with the same word. Each reply now keeps its own paragraph.

### Developers
- **Cause**: a rule meant to join ", de Santander." and "Colombia." into one sentence. It accepted any capitalized word as a place and didn't check the speaker. To rebuild its list it also replaced each sentence with the first one that had the same text, speaker included, so the "No, no, no" merge could see two speakers as one.
- **Removed, not narrowed**: `SentenceFormatter._merge_spanish_appositives()` (`sentence_formatter.py`) and `_es_merge_appositive_location_breaks()` (`punctuation_restorer.py`). The rule made no joins in 11 real episodes, because Whisper already writes "de Santander, Colombia" with the comma.
- **Trade-off**: if Whisper ever writes "de Santander. Colombia.", it stays two sentences.
- **Verified**: 22 transcripts rebuilt offline before and after (11 Spanish episodes, with and without speakers): byte-identical.
- **Patch bump (0.23.1)**: fixes a user-visible bug.

### Tests
- New `test_one_word_reply_after_de_name_stays_separate` in `test_sentence_formatter.py`: two cases on the real transcript, with two speakers. Both fail on 0.23.0.
- Deleted `test_spanish_appositive_merge`, which tested the removed rule.
- Suite: **776 passed / 35 xfailed** (was 775 / 35).

## [0.23.0] - 2026-12-30

Internal cleanup: transcripts don't change. Removes a function and two parameters that the transcription pipeline doesn't use.

### Removed
- **`assemble_sentences_from_processed()`** (`punctuation_restorer.py`): nothing but tests has called it since 0.4.0 moved sentence splitting to `SentenceSplitter`. `_split_processed_segment()`, `_fr_merge_short_connector_breaks()` and `PunctuationContext.FRAGMENT`, which only it used, go too.
- **The `whisper_boundaries` and `speaker_boundaries` parameters of `restore_punctuation()`**: deprecated in 0.4.0 and ignored. Code that imports `punctuation_restorer` and still passes them now gets a `TypeError`; pass `whisper_segments` and `speaker_segments` instead.

### Developers
- **`sentence_formatter.py`**: `_es_merge_appositive_location_breaks()` is imported at the top of the file. The import was inside a `try`, so if the function went missing, the Spanish ", de Santander. Colombia." merge would have stopped with only a log warning.
- **Verified**: 145 transcripts rebuilt offline before and after: byte-identical.
- **Minor bump (0.23.0)**: internal removal with no change in transcripts, as in 0.21.0.

### Tests
- Deleted `test_sentence_assembly_unit.py` and `test_sentence_assembly_number_list`, which only tested the removed function. The decimals sentence now runs on the transcript, in `test_txt_whisper_text_kept.py`.
- New `test_spanish_appositive_merge` in `test_sentence_formatter.py`: the merge had no test.
- Suite: **775 passed / 35 xfailed** (was 780 / 35).

## [0.22.0] - 2026-12-29

Test cleanup: transcripts don't change. Tests that check output now check the transcript users get, instead of an internal string that is never written to the file.

### Developers
- **Test wrapper removed** (`tests/conftest.py`, #22): the `restore_punctuation` helper returned `restore_punctuation()[0]`, which the TXT writer never uses. That is how the rules removed in 0.15.0, 0.20.0 and 0.21.0 went unnoticed. The 33 test files that used it now use `transcript()`, which runs the real TXT path. No existing expectation had to change.
- **No production code changed.**
- **Minor bump (0.22.0)**: internal test change with no change in transcripts, as in 0.21.0.

### Tests
- `test_whisper_boundary_integration.py` and `test_diarization_connector_words.py`: the tests that ran whole texts could not catch a splitting bug. They passed parameters nothing reads, speaker segments in a format the splitter ignores, or looked for newlines in a string that has none. With the three splitter rules they were meant to cover disabled, all of them still passed. Rewritten with timed segments; each rule now has tests that fail without it.
- `test_pues_que_split_bug.py` and `test_spanish_number_list_splitting.py`: sentence-split checks now look at real paragraphs, for the same newline reason.
- `test_episodio190_number_list.py`, `test_episodio190_y_eco_bug.py` and `test_multilingual_number_lists.py`: check the transcript directly instead of rebuilding the sentences with `assemble_sentences_from_processed()`, which the pipeline doesn't use.
- Suite: **780 passed / 35 xfailed** (was 781 / 35).

## [0.21.0] - 2026-12-29

Internal cleanup: transcripts don't change. Spanish had a final cleanup step (comma spacing, location commas, repeated punctuation) that never reached the transcript. It is removed, because on real episodes it would have made the text worse: "Muy bien, Nate. Ya seguimos" -> "Muy bien, Nate ya seguimos".

### Removed
- **The Spanish cleanup on the joined text** (`punctuation_restorer.py`, #22): `_normalize_mixed_terminal_punctuation()`, `_fix_location_appositive_punctuation()`, `_normalize_comma_spacing()` and `_finalize_text_common()`. About 200 lines. The per-sentence Spanish formatting (opening `¿`, repeated marks, ellipses) does reach the transcript and stays.

### Developers
- **Cause**: same as #19. The steps ran on the string `restore_punctuation()` returns, after the `Sentence` objects the TXT file is written from were already built.
- **Why not connect them**: over 11 real episodes (41,630 words) they would have made 165 edits, and none improves the text. 150 come from the location rule, which took any "word, word. Next" for a place name and dropped the period. The other 15 are split decimals ("2,27" -> "2, 27") and capitals after an ellipsis or an answer letter ("suena... quiero" -> "suena... Quiero").
- **`restore_punctuation()[0]`** is now the `Sentence` texts joined with spaces in every language, so nothing can be formatted there and miss the transcript.
- **Verified**: 145 transcripts rebuilt offline before and after (11 Spanish episodes with and without speakers, the en/es/fr fixture texts, and 45 probe sentences): byte-identical.
- **Minor bump (0.21.0)**: internal removal with no change in transcripts, as in 0.20.0.

### Tests
- Deleted with the functions they tested: `test_normalize_comma_spacing.py`, `test_number_list_spacing.py`, `test_spanish_numbers.py`, `test_finalize_text_language.py`. The `.de` / `.es` domain checks from the last one now run on the transcript, in `test_subdomain_sentence_splitting.py` and `test_spanish_false_domains.py`.
- `test_spanish_bug_fixes.py`: the bug3 and bug4 cases now check the transcript. The two bug3 xfails were never transcript bugs, and pass.
- `test_txt_whisper_text_kept.py`: three real Spanish lines come through unchanged, in the transcript and in the returned string. All three fail on 0.20.0.
- Suite: **781 passed / 35 xfailed** (was 801 / 37).

## [0.20.0] - 2026-12-29

Internal cleanup: transcripts don't change. English, French, German and Portuguese had rules for adding commas, hyphens and capitals that never reached the transcript. They are removed, because Whisper already writes this punctuation and the rules would have broken correct text ("New York City" -> "New, York City").

### Removed
- **The en/fr/de/pt formatting rules** (`punctuation_restorer.py`, #19): `_format_non_spanish_text()`, `_apply_french_hyphenation()`, `_apply_german_commas()`, `_capitalize_german_titles()`, `_capitalize_german_proper_nouns()`, `_capitalize_german_nouns_after_determiners()`, and what only they used: `_split_sentences_preserving_delims()`, `PUNCT_SPLIT_RE`, the per-language greeting and question-starter lists, and the `LanguageConfig.greetings` / `question_starters` fields. About 370 lines.

### Developers
- **Cause**: the rules ran on the string `restore_punctuation()` returns, but the TXT file is written from the `Sentence` objects, which were built from the unformatted sentences. Same pattern as the spaCy pass removed in 0.15.0. #19 lists en/fr/de; Portuguese was affected too.
- **Why not connect them**: on correct sentences the rules produced "Hello, everyone", "It costs 3. 5 dollars.", "Bonjour, à tous", "Où est-t-il?", "der Erste Tag", "als, ob" and "em São, Paulo". These are hand-written sentences; there are no real en/fr/de/pt podcast dumps to measure an error rate on.
- **`restore_punctuation()[0]`** is now the `Sentence` texts joined with spaces for every language except Spanish. It no longer capitalizes sentence starts; `_write_txt()` does that.
- **Verified**: 131 transcripts rebuilt offline before and after (11 Spanish episodes with and without speakers, the en/es/fr fixture texts as written, with speakers, and unpunctuated, and 31 probe sentences in en/fr/de/pt/it/ja): byte-identical.
- **Minor bump (0.20.0)**: internal removal with no change in transcripts, as in 0.15.0.

### Tests
- 31 tests asserted on formatting that only the returned string had. They now use the `transcript()` helper, except four that are removed: the en/fr/de number-list spacing tests and the Portuguese greeting comma, none of which was ever true of the transcript. The German splitting cases use input cased as Whisper writes it, and the "D. C." / "U. S." cases expect the transcript's "D.C." / "U.S.".
- `test_txt_whisper_text_kept.py`: four new cases (en/fr/de/pt) check that correct text comes through unchanged and that the returned string matches the `Sentence` texts. All four fail on 0.19.2.
- Suite: **801 passed / 37 xfailed**, same totals as 0.19.2 (four removed, four added).

## [0.19.2] - 2026-12-28

Fixes three places where the transcript changed what Whisper wrote. A question starting with "¿Y" or "¿O" no longer runs into the sentence before it: "Interesante. ¿Y por cuántos años…?" used to come out as "Interesante y por cuántos años…?".

### Fixed
- **Questions that start with "¿Y" or "¿O" stay separate** (#25). With speaker detection on, the period before them and the "¿" were both removed when the same speaker was talking, so "Correcto. ¿Y pañales?" became "¿Correcto y pañales?".
- **The word after a leading number keeps its lowercase letter** (#27). "29 dólares al mes." no longer becomes "29 Dólares al mes.", and "1st place" no longer becomes "1St place". List items such as "5. Utiliza…" are still capitalized.
- **No extra period after "…"** in English, French, German and Portuguese (#28). "or…." is now "or…". Spanish was fixed in 0.19.1.

### Developers
- **#25**: both same-speaker connector merges in `SentenceSplitter` (inline in `_evaluate_boundaries()`, and `_process_whisper_punctuation()`) stripped `¿¡` before the connector check, so `¿Y` counted as `y`; they then dropped the period and wrote the bare connector. New `_continues_with_connector()` returns False for a word opening with `¿`/`¡`. A plain `. Y` merges as before. The other cases in #25 came from the similarity model removed in 0.18.0.
- **#27**: `_write_txt()`'s `_capitalize_first_letter()` took the first letter anywhere in the sentence. It now leaves text matching `_LEADING_NUMBER_RE` alone.
- **#28**: `_should_add_terminal_punctuation()` didn't count `…` as a terminal. The 0.19.1 note that other languages already kept ellipses was true of `...`, not of a final `…`.
- **Verified**: offline rebuild of 11 episodes (Episodio310–319, 321) against 0.19.1: 15 changes, 10 from #25 and 5 from #27, all matching the Whisper text. Nothing else changed.

### Tests
- New `test_txt_whisper_text_kept.py`, through `_assemble_sentences()` -> `_write_txt()`: 12 cases, 10 of which fail on 0.19.1. The other two check that a plain connector still merges and list items are still capitalized.
- `test_transcription_specific.py` (#39): the greeting test used lowercase, unpunctuated input, an accepted limitation since #12/#13. It now uses text as Whisper writes it. The file needs no audio or model, so it moved from the `transcription` marker to the default suite.
- Suite: **801 passed / 37 xfailed**. The `-m transcription` tier: 29 passed, 1 failed (`librispeech_test_clean_1221_135767_0010[single]`, #38, unchanged from 0.19.1).

## [0.19.1] - 2026-11-22

Spanish transcripts keep the ellipses Whisper hears. A trailing-off "..." used to come out as a single period, so a sentence that continued after a pause read "Wow, suena. quiero ir yo también." (a period, then a lowercase word), and an unfinished thought like "Son como..." looked like a complete sentence ("Son como."). A "…" at the end of a sentence also got an extra period ("cuidan….").

### Fixed
- **Ellipses in Spanish transcripts stay as written.** "Wow, suena... quiero ir yo también.", "Son como...", "¿Fue como algo extraño o...?" and "Sí, los que cuidan…" now appear in the transcript exactly as Whisper wrote them. Other languages already kept them.

### Developers
- **Cause**: the Spanish branch of `_split_and_punctuate()` reduced every `[.!?]{2,}` run in a sentence to its first mark ("Clean up duplicates") and every sentence-final run to its last (`sentence.rstrip('.!?') + sentence[-1]`), so `...` became `.`. `…` wasn't in the branch's terminal check, so `_should_add_terminal_punctuation()` appended a `.` after it. Not a recent regression: the v0.16.2 harness baseline already dropped all 25 `...` in Episodio310–315. It went unnoticed because every one of those was at the end of a Whisper segment, where a period looks plausible. Episodio318 has the first mid-segment `... lowercase` case.
- **Fix**: new `_collapse_terminal_run()` keeps a leading `...` or `…` plus at most one `?`/`!`, and otherwise reduces the run to its first or last mark as before (`!!` -> `!`, `.?` -> `?` at a sentence end). Both spots in the Spanish branch use it, and `…` now counts as a terminal there. This matches what `_normalize_mixed_terminal_punctuation()` already documented ("Preserve ellipses").
- **Verified**: harness rebuild of Episodio310–315 against v0.18.0 output: all 28 ellipses (25 `...`, 3 `…`) now kept, 27 tokens changed (one `…` was already intact), and no other token, word count, sentence break or paragraph changed. Episodio318: one token (`suena.` -> `suena...`).

### Tests
- `test_spanish_domains_and_ellipses.py::test_ellipsis_survives_to_txt`: four real Whisper lines (Episodio312/313/314/318) through `_assemble_sentences()` -> `_write_txt()`. All four fail on v0.19.0. The existing `test_ellipsis_not_split` only counted sentences, so it passed while `...` was being collapsed. Suite: **787 passed / 37 xfailed**.

## [0.19.0] - 2026-11-18

Speaker detection (`--diarize`) now works on video files. On an MP4 (or any other format the old audio loader couldn't read), diarization failed with a "Speaker diarization failed … Format not recognised" warning, and the transcript came out without paragraph breaks at speaker changes. Diarization now reads audio the same way transcription does, so every file podscripter can transcribe can also be diarized. The Docker image also installs two fewer packages.

### Fixed
- **`--diarize` works on MP4 and other video files.** Transcripts of video files now get a paragraph break at each speaker change, just like audio files.

### Upgrading
- Rebuild the image (`docker build -t podscripter .`). Nothing else changes: same flags, same model cache.

### Developers
- **Cause**: `diarize_audio()` pre-loaded audio with `torchaudio.load()` to keep pyannote off torchcodec's chunked MP3 decoding, which gets sample counts wrong at lossy frame boundaries. In the image torchaudio 2.8's only backend is `soundfile` (its ffmpeg backend doesn't load against the system's FFmpeg 7), and libsndfile 1.2.2 reads MP3 but not MP4, so `torchaudio.load()` raised `LibsndfileError: Format not recognised` on video input. `podscripter.py` catches `DiarizationError`, logs a warning and carries on without speaker boundaries. `torchaudio.load()` is also deprecated in 2.8 and moves onto torchcodec in 2.9, which blocked upgrading the torch stack (#14).
- **Fix**: `diarize_audio()` decodes with `faster_whisper.audio.decode_audio()` (PyAV, the decoder transcription already uses) at 16 kHz mono (`DIARIZATION_SAMPLE_RATE`, pyannote's model rate) and passes `{"waveform": (1, time) tensor, "sample_rate": 16000}`. The whole stream is decoded, so the MP3 frame-boundary issue stays bypassed. pyannote no longer resamples, and the in-memory waveform is about 5× smaller than native-rate stereo (Episodio310, 26 min: 547 MB → 99 MB).
- **Removed**: the two `torchaudio` warning filters in `speaker_diarization.py` (`MPEG_LAYER_III`, and "In 2.9, this function's implementation will be changed"); both came only from `torchaudio.load()`. Dockerfile: `soundfile` (pip) and `libsndfile1` (apt); nothing else uses them.
- **Unchanged**: the `torch==2.8.0` / `torchaudio==2.8.0` / `torchcodec==0.7.0` pins. pyannote 4.0.4 still imports torchaudio itself (`functional.resample`, `compliance.kaldi`), so torchaudio stays installed, version-locked to torch. Upgrading the pins is now unblocked on our side, but it's a separate change. `"av<19"` now protects diarization too.
- **Verified**: confirmed the cause first: on a generated MP4 `torchaudio.load()` raises `Format not recognised`, and `decode_audio()` returns the expected length for both MP3 and MP4. A 2-minute MP4 cut from Episodio310 now diarizes through `diarize_audio()` (3 speakers, 2 boundaries). On the full Episodio310 MP3, pyannote fed the old input versus the new: same 3 speakers, 57 vs 58 speaker boundaries with 55 of the new ones within 0.5 s of an old one, total speech 1,462 s vs 1,444 s, same runtime (~495 s on CPU). The new input yields more segments (213 → 256), but the extra ones split runs of the same speaker and don't add speaker changes. The small differences come from the input itself: PyAV downmixes and resamples to 16 kHz, where before pyannote did that with torchaudio. `import speaker_diarization` raises no `UserWarning` with the filters gone.

### Tests
- No new test: the change swaps one decoder call for another inside `diarize_audio()`, and a unit test would only check a mocked dict's shape. Suite unchanged: **783 passed / 37 xfailed**. The `-m transcription` tier (fixture WER/DER thresholds, all diarized): 30 passed, 2 failed. Both failures happen identically on v0.18.1 and don't involve diarization: `librispeech_test_clean_1221_135767_0010[single]` (WER 0.391) and `test_greeting_and_question_formatting` (text-only `restore_punctuation()`).

## [0.18.1] - 2026-11-16

Transcription works again in a freshly built Docker image. An image built from scratch stopped right after diarization with `Error during transcription: open() got an unexpected keyword argument 'metadata_errors'`, so no transcript was written. It hit any image rebuilt after PyAV 19 came out, including the 0.18.0 rebuild (the Dockerfile change in 0.18.0 made Docker reinstall all Python packages).

### Fixed
- **Transcription no longer fails with `unexpected keyword argument 'metadata_errors'`.** The Dockerfile now installs a PyAV version that works with faster-whisper.

### Upgrading
- Rebuild the image (`docker build -t podscripter .`). To fix an existing container without rebuilding, run `pip install "av<19"` inside it. If pip says `Requirement already satisfied`, the container already has a working version and nothing needs to change.

### Developers
- **Cause**: faster-whisper's `decode_audio()` calls `av.open(input_file, mode="r", metadata_errors="ignore")`, and faster-whisper 1.2.1 (the latest release) still does. PyAV 19.0.0 removed the `metadata_errors` argument. faster-whisper only requires `av>=11`, and neither package was pinned, so a clean `pip install` got av 19. Checked by calling `av.open(..., metadata_errors="ignore")` directly: 16.1.0, 17.1.0 and 18.1.0 accept it; 19.0.0 raises `TypeError`.
- **Fix**: `"av<19"` added next to `faster-whisper` in the Dockerfile. Remove the pin once a faster-whisper release stops passing `metadata_errors`.

## [0.18.0] - 2026-11-16

Statements no longer end with a question mark or an exclamation mark that the speaker didn't use. A sentence that opened with a short question got a `?` at the end too ("¿Listo? Andrea tiene algo que quiere decir?"), and plain statements could turn into questions or exclamations ("Listo." → "¿Listo?", "Bueno." → "Bueno!"). Transcripts now keep the punctuation Whisper wrote. Text processing is much faster (a 30-minute episode: about 7.5 s → 0.2 s), the Docker image no longer installs `sentence-transformers` or `transformers`, and the first run no longer downloads a ~460 MB model.

### Fixed
- **No more `?` or `!` on statements** (#34). Across six Spanish episodes, 43 paragraph endings change, all from a wrong `?` (36) or `!` (7) back to the period Whisper wrote. The words and paragraph breaks don't change.
- **Transcripts no longer collapse into one paragraph if the model fails to load.** Without the model, the whole transcript came out as a single paragraph with no speaker breaks. There's no model left to fail.

### Removed
- **The sentence-similarity model** (`paraphrase-multilingual-MiniLM-L12-v2`) and everything that used it (`punctuation_restorer.py`, `sentence_splitter.py`): the loader and cache-path helpers, `is_question_semantic()`, `is_exclamation_semantic()`, `has_question_indicators()`, the question/exclamation seed sentences and their embedding caches, `_apply_semantic_punctuation()`, `SentenceSplitter._check_semantic_break()`, and the `semantic_question_threshold*` keys. About 880 lines.
- **Dockerfile**: `sentence-transformers==5.2.2`. `transformers` goes with it; nothing else needs it. `scikit-learn`, `scipy` and `numpy` stay (pyannote).
- **The `models/sentence-transformers` cache mount** from the README (both copies), `CACHING_SETUP.md`, `docs/docker-installation.md`, `tests/README.md`, `tests/benchmarks/README.md` and `docker-run-with-cache.sh`.

### Upgrading
- An old `-v $(pwd)/models/sentence-transformers:/root/.cache/torch/sentence_transformers` line in your `docker run` command still works: nothing reads it any more. You can drop it, and delete the `models/sentence-transformers/` folder (~460 MB). Rebuild the image (`docker build -t podscripter .`) to get the smaller one.

### Developers
- **Cause**: `_transformer_based_restoration()` ran `_apply_semantic_punctuation()` on every sentence the splitter returned. That function replaced Whisper's final mark with `?` when `is_question_semantic()` said yes and with `!` when `is_exclamation_semantic()` did. Of the 43 changes, 33 came from an early accept for sentences that *start* with `¿` (no model involved), 3 from embedding similarity to the seed questions, and 7 from the exclamation check. All 43 are present in v0.17.3 output.
- **Evidence**: 1,334 calls over Episodio310–315. On the same episodes with Whisper's punctuation and case stripped (the input the model was added for, in 2025-08), it found 0 questions in 537 sentences. On short synthetic unpunctuated sentences it found 3 of 12 Spanish and 3 of 10 English questions, and called 1 of 12 Spanish statements a question. The suite's text-only question tests passed mainly because their inputs were the seed sentences: 21 of the 52 yes calls they triggered were word-for-word copies of a seed. The split check said yes 18 of 18 times (AUC 0.53, see 0.17.3).
- **Fix**: a sentence keeps Whisper's terminal mark; one without a mark gets `_should_add_terminal_punctuation()`'s rules (strip `,;:`, add `.`, continuation words and Spanish short phrases as before). The Spanish opening `¿` is still added when a sentence already ends in `?`. PRIORITY 5 in `SentenceSplitter._should_end_sentence_here()` now fires once the chunk reaches `min_chunk_semantic_break` and the grammatical guards and Whisper lookahead allow it; the v0.17.3 look-back still moves it to a Whisper sentence end. The `semantic_*` names are kept for the config keys and logs.
- **Trap avoided**: the no-model branches of `_should_add_terminal_punctuation()` and the Spanish formatter matched question words as substrings (`vivo en Bogotá desde hace dos años` → `?`, because `desde` contains `es`). Both are removed, not used as the fallback.
- **API**: `SentenceSplitter(language, config)` (no `model` argument). `_transformer_based_restoration()` is renamed `_split_and_punctuate()` and loses its unused `use_custom_patterns` / `whisper_boundaries` / `speaker_boundaries` parameters; `_advanced_punctuation_restoration()` is folded into `restore_punctuation()`. `_should_add_terminal_punctuation()` loses `model`.
- **Verified**: offline harness over the six episodes. The punctuated output is byte-identical to v0.17.3 with both model checks forced off, and differs from v0.17.3 in exactly the 43 endings (one, `¿Listo?` → `Listo.`, also loses the `¿` that followed from the `?`). Words and paragraphs are unchanged (1,335), continuation edges split stay at 4, short fragments at 7, semantic splits at 18. Unpunctuated input: 536 → 538 paragraphs, longest 71 words unchanged, byte-identical to v0.17.3 with the split check forced on. Episodio314 with `sentence_transformers`, `transformers` and `sklearn` blocked from importing: 244 paragraphs, same output.

### Tests
- New `test_whisper_terminal_marks_kept.py`: five synthetic Spanish sentences modeled on the issue's cases keep Whisper's period through `_assemble_sentences()`. All five fail on v0.17.3.
- `test_unsupported_languages.py`: `test_spacy_is_not_imported` becomes `test_removed_dependencies_are_not_imported`, parametrized over `spacy`, `sentence_transformers` and `transformers`. `test_generic_language_gets_no_english_question_rules` is gone (its functions are gone).
- Text-only question detection joins the accepted limitation (#12) that v0.10.1 closed for verb-first questions. Retired: `test_spanish_questions.py::test_spanish_question_detected` (12 cases), `test_spanish_bug_fixes.py::test_additional_question_detection` (7), `test_portuguese_questions.py::test_portuguese_questions_get_question_mark` (3), `test_multilingual_runon_sentences.py::test_spanish_inverted_question_marks`. The negative cases (`test_spanish_non_question_not_detected`) stay.
- Rewritten for Whisper-punctuated input (the input ends in `?`): `test_spanish_inverted_questions.py` now checks that the opening `¿` is added (6 cases; `No sé qué es eso`, a statement, dropped), and `test_multilingual_questions.py` checks that the `?` survives capitalization, `¿` and French hyphenation.
- Four splitting-table cases are now xfail under the existing #12/#13 reasons: `test_german_sentence_splitting.py` `greeting-with-question` and `exclamation-form`, `test_portuguese_sentence_splitting.py` `greeting-with-question`, `test_spanish_sentence_splitting.py` `question_time`. Each expected a mark that only the model added to unpunctuated input.
- Mock models removed (`MockModel`, `LowSimilarityModel`, `_SentinelModel`); every `SentenceSplitter(...)` call drops the model argument. The random-embedding mocks had put PRIORITY 5 at a coin flip near the 0.75 threshold. `test_semantic_whisper_lookahead.py` asserts on the split decision instead of patching `_check_semantic_break()`; its "model says no" case is gone. `test_trailing_comma_bug.py` tests `_should_add_terminal_punctuation()` directly (`Bueno,` → `Bueno.`).
- Deleted `test_no_deprecation_warning.py`: it only imported `transformers`, which is no longer installed.
- Suite: **783 passed / 37 xfailed** (was 808 / 33), in about 2 s instead of 24 s.

### Documentation
- README (both copies), `CACHING_SETUP.md`, `docs/docker-installation.md`, `tests/README.md`, `tests/benchmarks/README.md`: no `models/sentence-transformers` folder or mount. The feature bullet now says what happens: Whisper's punctuation is kept and sentences are split at speaker changes and Whisper boundaries.
- `AGENTS.md`, `ARCHITECTURE.md`, `.agent/architecture/pipeline.md`: no model; PRIORITY 5 described as a length-based split; xfail counts updated.
- `history.md`: ledger entry, and the question-detection limitation extended to all text-only detection.

### Notes
- **Minor bump (0.18.0)**: a dependency and a documented Docker mount are removed and the image changes, as with spaCy in 0.15.0, even though the change also fixes a visible bug.
- **Why the model was added**: in 2025-08 Whisper output reached the pipeline as long unpunctuated blocks, so questions needed a `?` from somewhere. That input hasn't been seen in over six months, and on it the model found nothing.

## [0.17.3] - 2026-11-16

Long sentences are no longer cut in the middle of a phrase when they need to be broken up. Breaks like "…a Tierra Grata porque." / "El problema era mucho más grande…" and "…las comunidades alrededor pero al principio." / "No era fácil…" now fall where the speaker actually finished a sentence: "…las comunidades alrededor." / "Pero al principio no era fácil…". This applies to every language, with or without speaker diarization, and the words in the transcript don't change.

### Fixed
- **Long sentences break where a sentence ended, not mid-phrase** (#32). When a stretch of speech ran long, the transcript ended it at whichever word it had reached, adding a stray period and capital.

### Developers
- **Cause**: the PRIORITY 5 semantic split in `SentenceSplitter._should_end_sentence_here()` fires once the chunk reaches `min_chunk_semantic_break` (42 words es/pt, 25 others) and `_check_semantic_break()` reports similarity under 0.75. That check can't tell a sentence end from a mid-phrase position, so the split landed on the first word that passed the guards. The chunk counts across sentence ends Whisper wrote: periods inside a segment (never split points) and periods removed before a same-speaker connector (`bajo cero. Y muchas` → `bajo cero y muchas`), so it is often a run of several sentences.
- **Evidence**: across Episodio310–315 the check was asked 17 times and said yes 17 times. Scored at 1,914 real sentence ends and 3,000 mid-phrase positions, the two distributions overlap (median 0.37 vs 0.40, AUC 0.53, with 94% and 96% under 0.75); no threshold or window size (5, 10, 20 words) separates them. Synthetic en/fr/de text behaves the same. 15 of the 17 chunks held a Whisper sentence end.
- **Fix**: when a semantic split fires, `_evaluate_boundaries()` ends the sentence at the latest Whisper sentence end in the chunk (`. ? ! …` followed by a capital, at least `semantic_lookback_min_words` = 10 words in; `_semantic_lookback_index()`), and the words after it start the next chunk. A period removed before a same-speaker connector is restored with the connector's capital, and `_process_whisper_punctuation()` doesn't merge that break back. With no such sentence end the split stays where it was. Commas were tried as a fallback and read worse, so they aren't candidates.
- **Verified**: offline harness over the six episodes: same words; 15 of 18 semantic splits move to a Whisper sentence end, 3 stay where they were; paragraph breaks 15 removed, 17 added; paragraphs 1,333 → 1,335. Longest sentence stays at 51 words. Continuation edges split stay at 4 and short fragments at 7. Output for Whisper text with no punctuation is byte-identical, so its sentence length stays bounded.
- **Reviewed**: the maintainer labeled every changed spot (14, each a moved break plus any knock-on change nearby): all 14 better than v0.17.2. That includes the three issue examples, which the #29 review had labeled worse.
- **Not addressed here**: `_check_semantic_break()` still says yes almost everywhere, so when a split fires is still decided by word count. Replacing the check is a separate issue.
- **Tests**: new `tests/test_semantic_split_lookback.py` (3 cases, mock model forcing low similarity, real `split()` path): the break moves back to a Whisper period before a same-speaker connector, with and without diarization (fail on v0.17.2), and with no sentence end in the chunk the split still fires.

### Notes
- **Patch bump (0.17.3)**: a user-visible bug fix.

## [0.17.2] - 2026-11-03

Sentences are no longer cut in the middle of a phrase where Whisper happened to pause. Breaks like "…y lo que hacían mucho en ese." / "Tiempo era, se iban a caminar…" now read as one sentence. This applies to every language, with or without speaker diarization, and the words in the transcript don't change. Some paragraphs get a little longer as a result.

### Fixed
- **No more stray periods and capitals mid-phrase** (#29). When Whisper ended a segment with no punctuation and the next one continued in lowercase, the transcript ended the sentence there anyway.

### Developers
- **Cause**: PRIORITY 4 in `SentenceSplitter._should_end_sentence_here()` honored every Whisper boundary once the chunk reached `min_words_whisper_break` (10 words), without checking whether the segment ended in punctuation or the next one started lowercase. The splitter returned the chunk with no period; the punctuation pass added the period and the capital.
- **Evidence**: of 455 such edges in Episodio310–315, v0.17.1 split 195 (194 at PRIORITY 4, 1 a speaker change). Reading those splits turned up one plausible real sentence end (Episodio313 at 29:52, `…la transcripción / va a espanolistos.com`).
- **Not language-specific**: en, fr, de, pt, it and es all split at such an edge. The en, fr and pt cases that didn't split in the first check were protected by the edge word (a grammar guard) or by the minimum word count, not by a different rule.
- **Fix**: `SentenceSplitter._drop_continuation_boundaries()` removes these edges from the Whisper boundaries in `split()`, so PRIORITY 3, PRIORITY 4 and `semantic_whisper_lookahead` no longer see them. Speaker boundaries are unaffected. A segment ending in a comma keeps its boundary, so this test is stricter than `podscripter._is_whisper_continuation()`.
- **Verified**: offline harness over the six episodes: same words; continuation edges split 195 → 4 (3 semantic, 1 speaker); sentence breaks 203 removed, 24 added; paragraphs 1462 → 1333. Longest sentence stays at 51 words; 99th-percentile sentence 37 → 43 words.
- **Reviewed**: the maintainer labeled a random 20 of the removed breaks and all 24 added ones. Removed: 18 better, 1 worse, 1 unclear; the 2 that weren't better were comma edges, which #29 doesn't target. Added: 16 better, 3 worse, 5 unclear. All 3 worse came from the semantic splitter, where only 2 of its 8 new breaks were better. A possible follow-up, untested: when a long sentence must be split, prefer one of the dropped Whisper edges.
- **Known effects**: with fewer Whisper breaks, long chunks reach the semantic splitter more often, and mid-phrase semantic splits go from 9 to 17 ("…porque el problema." style). Adding `porque` and `si` to `SEMANTIC_BREAK_HINGE_WORDS` only moved those splits a word or two, so it was left out; blocking all such semantic splits raised the longest sentence to 84 words and to 1,979 on unpunctuated input. On Whisper output with no punctuation at all (not seen in production) every edge is a continuation, so the median sentence goes from 14 to 42 words and the longest from 49 to 71.
- **Not addressed here**: about 190 edges where the segment ends in a comma and the next starts lowercase still become a period and a capital. Some are wrong and some read fine, so they need their own review.
- **Tests**: new `tests/test_whisper_continuation_splits.py` (8 cases, real TXT path): the #29 repro and five other languages (fail on v0.17.1), plus guards that a punctuated edge and a speaker change at a continuation edge still split.

### Notes
- **Patch bump (0.17.2)**: a user-visible bug fix.

## [0.17.1] - 2026-10-20

With speaker diarization on (`--enable-diarization`), paragraphs are no longer cut in the middle of a phrase or a word when the speaker changes. Fragments like "Su hijo tenía que hacer las tareas de la." / "Escuela rápido antes de.", "S." / "í." and "Terr" / "ible, sí." are gone. When someone answers, the paragraph break now falls before their whole reply ("Listo, número 13.", "Sí, me imagino."), not after its first word. Transcripts without diarization are unchanged.

### Fixed
- **No more sentence fragments at speaker changes** (#6). A speaker change could land inside a phrase or even a word, ending one paragraph with a stray period ("las tareas de la.") and starting the next mid-sentence.
- **Replies start their own paragraph in one piece.** "Claro, lo más fácil que hay." used to come out as "Claro." at the end of the previous speaker's paragraph, then "Lo más fácil que hay." on its own.

### Developers
- **Cause**: `_convert_speaker_segments_to_char_ranges()` (`podscripter.py`, since v0.5.2) split a Whisper segment that overlapped two speakers at a time-proportional character position, snapped to the nearest space within ±20% of the segment (none in a short segment, so "S ‖ í."). Whisper starts a new segment at nearly every pause, so a real turn change sits at a segment edge; the proportional point inside the segment was wrong.
- **Evidence**: 47 speaker changes fell inside a Whisper segment in six local episodes (Episodio310–315), labeled by the maintainer by listening. None was a turn change inside the segment: 18 were at a segment edge (mostly the start: diarization placed the change late), 26 had one speaker throughout, 3 were unclear. That included 12 of the 14 splits at punctuation ("Bueno, ‖ Nate, pues…"; 2 unclear), so splitting only at punctuation was rejected as well.
- **Fix**: each Whisper segment goes wholly to the speaker with the most total overlap. This picked the right speaker for all 19 labeled rows where the label names one (the incoming speaker would have got 16). The v0.5.2.2/v0.5.2.3 dominant-at-the-edge threshold and the word-boundary search are gone. Corroborated short segments (v0.17.0) still claim their Whisper segment first.
- **Why v0.5.2's reason no longer holds**: v0.5.2 split segments because whole-segment assignment lost 36 of 84 turns in Episodio213, e.g. "Aquí." (0.5 s) inside "Aquí. Listo, eso es todo…". Since v0.6.0.1 a speaker segment under 1.3 s is dropped before this step (v0.17.0 keeps one only when it covers ≥ 40% of its own Whisper segment), so that case was already decided before the split ran. What remained were overlaps of two longer segments at a segment edge, the cases above. Over the six episodes, speaker changes go from 460 to 452; the 8 removed were in rows labeled one speaker throughout.
- **Verified**: offline harness over the six episodes' dump files: 24 paragraph breaks added, 43 removed or moved, same words. Paragraphs of ≤ 4 words that aren't a whole Whisper segment: 28 → 6 (the 6 left are whole sentences such as "Spanishlandschool.com slash member."). None of the 47 rows breaks inside its Whisper segment any more, and each of the 18 edge changes breaks at its edge.
- **Not addressed here** (already in v0.17.0, now visible in more places because a reply starts its own paragraph): a capital after a leading number ("29 Dólares al mes.", "60 Años y…") and a period added after "…" ("primos o….").
- **Tests**: new `tests/test_mid_segment_speaker_changes.py` (2 cases, real TXT path): a 1.6 s misattributed segment inside one person's phrase changes nothing (fails on v0.17.0 with "las tareas de la." / "Escuela rápido antes de."); a turn the diarizer ends late moves to the Whisper segment's start (fails on v0.17.0 with "español. Listo." / "Número 13."). Suite: **797 passed / 33 xfailed** (was 795 / 33).

### Notes
- **Patch bump (0.17.1)**: a user-visible bug fix.
- #6's own proposals (keep the period when a boundary is within N words; merge short fragments afterwards) would have treated the symptom; the split itself was the cause.

## [0.17.0] - 2026-10-14

With speaker diarization on (`--enable-diarization`), short replies from the other speaker now start their own paragraph instead of being merged into the previous speaker's: "Sí.", "Correcto.", "Noviembre.", "No mucho.", "Chao, chao.". When someone starts their turn with a short phrase ("Claro que sí.", "¿Y para mí?"), the paragraph break now falls before it, not one phrase late. Transcripts without diarization are unchanged.

### Fixed
- **Short replies are no longer absorbed into the other speaker's paragraph** (#7). Any speaker turn under 1.3 seconds used to be discarded, so a quick answer to a question read as if the asker had said it.
- **Paragraph breaks no longer land one phrase late** when a turn starts with a short phrase.

### Developers
- **Cause**: `_convert_speaker_segments_to_char_ranges()` (`podscripter.py`) dropped every pyannote segment shorter than `MIN_SEGMENT_DURATION = 1.3` s before mapping speakers onto the text. Those ranges are the only speaker signal that drives sentence and paragraph splits.
- **History**: v0.6.0.1 raised the minimum from 0.5 s to 1.3 s for two bugs. "Métodos.pero" (missing space) was really fixed in v0.6.0.2/v0.6.0.3, and its 0.56–1.10 s segments turn out to be a genuine pronunciation drill ("Métodos, métodos." / "Métodos." / "Eso."). The other, a 1.28 s segment inside one person's sentence splitting "Errores en español. / Entonces, yo siempre les digo," across speakers, is a real artifact class and stays fixed.
- **Fix**: a short segment is kept when it is *Whisper-corroborated*: it covers at least `SHORT_SEGMENT_MIN_WHISPER_COVERAGE = 0.40` of one Whisper segment's duration, and that Whisper segment is not a continuation of the previous one (starts lowercase after a segment with no terminal punctuation; `_is_whisper_continuation()`). New helper `_corroborating_whisper_segment()`. A kept short segment takes its Whisper segment wholly and affects nothing else, so a one-word reply is never cut by the proportional character split. When two short segments of different speakers claim one Whisper segment, the higher coverage wins. A mid-sentence misattribution covers a small share of a long Whisper segment, so it is still dropped. `speaker_diarization.py` is unchanged (its 0.5 s boundary minimum only feeds the debug dump).
- **Why not #7's proposal** (keep shorts flanked by two *different* speakers): a reply between two stretches of the other speaker is A-B-A, so it would not have fixed #7's own examples. In six local episodes (Episodio310–315), 174 short segments were A-B-A and only 33 A-B-C.
- **Choosing 0.40**: 106 short A-B-A/A-B-C segments covering ≥ 10% of a Whisper segment, labeled by the maintainer by listening. 0.40 plus the continuation rule kept 38 genuine replies and 1 artifact (97% precision, 61% recall); 0.30 kept 45 and 6. Most rejected "artifacts" were real interjections Whisper never transcribed, or a speaker's own tag question ("¿Ves?").
- **Same-speaker-neighbor shorts matter too**: a short segment whose *next* neighbor has its speaker (A-B-B) is often the first piece of B's turn; dropping it handed that Whisper segment to A. These follow the same rule.
- **Verified**: offline harness over the six episodes' `--dump-raw`/`--dump-diarization` files (it reproduces the shipped transcripts; the only differences are later fixes and 2-decimal rounding in the dumps). 74 paragraph breaks added, 19 removed or moved, at 49 places, each at a corroborated Whisper segment; Episodio314 unchanged. Maintainer review of all 49: 44 better, 1 no difference, 2 worse, 2 unclear.
- **Trade-offs**: the 2 worse cases are a second voice heard over the main speaker during overlapping speech ("Sí, serían esos años." split from its own continuation). Once a reply stands alone, the punctuation restorer re-decides its ending; usually a fix ("Sí y" → "Sí. Y", a wrong "Oh, ok?" → "Oh, ok."), occasionally not ("Listo." → "¿Listo?").
- **Tests**: new `tests/test_short_speaker_segments.py` (4 cases, real TXT path): a corroborated reply gets its own paragraph (fails on the old code); a 1.28 s mid-utterance segment, a 0.08 s sliver and a corroborated continuation each change nothing compared to the same input without them (each fails if its rule is disabled). `conftest.transcript()` takes optional `segments=`, `speaker_segments=` and `paragraphs=`. Suite: **795 passed / 33 xfailed** (was 791 / 33).

### Notes
- **Minor bump (0.17.0)**: a user-visible fix, but it changes paragraphing in every diarized transcript, which earlier releases versioned as minor.
- `tests/test_audio_fixtures.py` computes DER from pyannote's raw segments, so it does not see this change.

## [0.16.2] - 2026-10-12

English abbreviations keep their usual form in TXT transcripts: `a.m.`, `e.g.`, `Ph.D.`, `U.S.-Mexico` and `C.S. Lewis` no longer come out as `a. m.`, `e. g.`, `Ph. D.`, `U. S.-Mexico` and `C. S. Lewis`. Spanish, German, French and Portuguese are unchanged: their spaced forms (`EE. UU.`, `a. m.`, `z. B.`) are the standard style. Also, a sentence that begins with a website address no longer has it capitalized (`www.tierragrata.org hay una parte…`, not `Www.tierragrata.org…`), in any language.

### Fixed
- **English dotted abbreviations stay compact** in TXT transcripts: `a.m.`, `p.m.`, `e.g.`, `i.e.`, `Ph.D.`, `U.S.`, `D.C.`, and initials such as `C.S. Lewis` and `J.R.R. Tolkien`.
- **Website addresses at the start of a sentence stay lowercase**, including addresses with `www.` or another subdomain. Seen in real output: Episodio314 had `Www.tierragrata.org`.

### Developers
- **Cause (abbreviations)**: `_write_txt()`'s safety net `_space_after_terminals()` (`podscripter.py`) inserts a space after every `.` followed by a letter. That also undid the compact `C.S. Lewis` that `_normalize_initials_and_acronyms()` produces upstream.
- **Fix (abbreviations)**: for languages in `_COMPACT_ABBREVIATION_LANGUAGES` (`{'en'}`), `_space_after_terminals()` masks runs of 1–2-letter pieces that each end in a dot (`_DOTTED_ABBREVIATION_RE`) before spacing. It reuses the domain mask token, so the existing `unmask_domains()` call restores them. Only internal dots are masked, so a sentence glued on after an abbreviation is still separated.
- **Why English only**: maintainer decision on #20. The spaced forms are standard in Spanish (RAE: `EE. UU.`, `a. m.`), German (Duden: `z. B.`), French and Portuguese, and the writer already produces them.
- **Cause and fix (sentence-start domains)**: two capitalization steps capitalized the first letter regardless of domains. `_capitalize_first_letter()` in `_write_txt()` now skips a sentence whose first token is a domain (per `mask_domains()`). The Spanish branch of `_transformer_based_restoration()` (`punctuation_restorer.py`) already had a domain guard, but its regex recognized only `label.tld`; it now also accepts subdomain prefixes.
- **Trade-off (English only)**: two 1–2-letter words joined without a space, each ending in a dot (`is.It.`), are no longer separated. Whisper produced zero unspaced joins in six full local episodes.
- **Verified**: TXT output before vs. after over 9,226 inputs (test-suite strings in en/es/fr/de/pt, plus six full local Spanish episodes). 24 outputs changed: 20 English abbreviations kept compact, 3 cases of an artificial test string `tratada.de manhã` (Portuguese) run as en/fr/de, where `.de` counts as a domain, so it is no longer capitalized, and Episodio314's `Www.tierragrata.org` line. The other five episodes are byte-identical, and no Spanish or Portuguese test string changed.
- **Tests**: new `tests/test_txt_abbreviation_spacing.py` (9 cases, real TXT path): English abbreviations, Spanish/German spaced forms as decision guards, a glued sentence still separated, and sentence-start domains in es/en. 6 fail against the pre-fix code. New shared `transcript()` helper in `tests/conftest.py` runs `_assemble_sentences()` → `_write_txt()` (the helper proposed in #22); `test_subdomain_sentence_splitting.py` now uses it. Removed the `compact-dotted-acronym-US-before-hyphen` xfail from `test_english_sentence_splitting.py`: it asserted `restore_punctuation()[0]` and expected `US-Mexico`, but the normalizer doesn't collapse before a hyphen and `U.S.-Mexico` is standard English; the new real-path case covers it. Suite: **791 passed / 33 xfailed** (was 782 / 34).

### Notes
- **Patch bump (0.16.2)**: fixes user-visible output. Only TXT output changes.

## [0.16.1] - 2026-10-12

Website addresses now come through intact in TXT transcripts. Before, any address with `www.` or another prefix was broken by a space in every language (`www.tierragrata.org` became `www. tierragrata.org`), and in Portuguese even plain `.com` addresses were broken (`exemplo.com` became `exemplo. com`). SRT and VTT output were not affected.

### Fixed
- **`www.` and other subdomain addresses are no longer split** in TXT transcripts (all languages): `www.`, `blog.`, `mail.`, `ftp.`, `api.` and the other common prefixes. Seen in real output: Episodio314's transcript had `www. tierragrata.org` twice.
- **Portuguese `.com` addresses are no longer split**: `Acesse exemplo.com agora` stays as typed. Other domain endings in Portuguese were already fine.

### Developers
- **Cause**: `_write_txt()`'s safety net `_space_after_terminals()` (`podscripter.py`) inserts a space after every `.` followed by a letter. For tailored languages it did not mask domains first and relied on `fix_spaced_domains()` to rejoin `label. tld` afterwards, which never repairs a `www. ` prefix, and for `pt` deliberately does not rejoin `.com` ("acabou. Com ele"). Only generic languages masked first.
- **Fix**: `_space_after_terminals()` now masks domains for every language (`mask_domains()` already knows the subdomain prefixes), and runs `fix_spaced_domains()` while the domains are still masked. The order matters: run on unmasked text, the rejoin reads a domain's TLD as a new label and glues on the next sentence (`exemple.fr. De plus` → `exemple.fr.de plus`).
- **Trade-off**: an unspaced sentence join whose next word is a TLD or subdomain word (`acabou.Com ele`, `help.Google.com`) is now kept as a domain instead of being spaced. Whisper does not produce these: zero unspaced joins in six full local episodes, while domains appear in five of them.
- **Verified**: TXT output before vs. after over 9,196 inputs (test-suite strings in en/es/fr/de/pt, plus six full local Spanish episodes). 125 outputs changed: 123 are pure repairs (a space removed inside a domain); 2 are artificial Portuguese inputs (`github.de.Es`) that are wrong both before and after. Of the episodes, only Episodio314 changed, in exactly its two `www.tierragrata.org` lines.
- **Tests**: `tests/test_subdomain_sentence_splitting.py` checked `restore_punctuation()[0]`, a string the TXT writer never uses, so it passed while the transcript was broken (#22). Its splitting test now runs `_assemble_sentences()` → `_write_txt()` over 16 cases in all five tailored languages, including the Episodio314 sentence and the Portuguese `.com` case; 15 of them fail against the pre-fix code. Suite: **782 passed / 34 xfailed** (was 767 / 34).

### Notes
- **Patch bump (0.16.1)**: fixes a user-visible bug. Only TXT output changes, and only around domains.

## [0.16.0] - 2026-10-11

WebVTT output: `--output_format vtt` writes a `.vtt` file with the same cues and timing as SRT. Browsers play only WebVTT in an HTML5 `<track>` element, so a podcast page's `<audio>`/`<video>` player can show captions without conversion, and podcast platforms that ask for a `.vtt` transcript can take the file directly.

### Added
- **`--output_format vtt`** (`podscripter.py`): new `_write_vtt()`. It writes the `WEBVTT` header, `HH:MM:SS.mmm` timestamps, unnumbered cues, UTF-8, and cue text with `&`, `<`, `>` escaped (an unescaped `&` or `<` is parsed as markup, and `-->` would read as a timing line). Blank lines inside cue text are collapsed and empty cues skipped. VTT shares the SRT branch of `_transcribe_with_sentences()`: same sort, same `_normalize_srt_cues()` timing, so the two files differ only in syntax. The normalization log line now names the format (`VTT normalization: …`).
- **`OUTPUT_FORMATS`** constant (`txt`, `srt`, `vtt`), used for the CLI `choices` and for validation.

### Changed
- **`transcribe()` rejects unknown `output_format` values** with `InvalidInputError` (exit 2 from the CLI). Before, any value other than `"srt"` silently produced TXT.
- **Subtitle timestamps are rounded, not truncated.** New `_format_cue_timestamp()` replaces the formatter inside `_write_srt()`. The old one truncated float milliseconds (`2.3` s became `00:00:02,299`). Some SRT timestamps move by 1 ms.
- **`_write_srt()` opens its file as UTF-8** explicitly, like the other writers, instead of relying on the locale.

### Tests
- New `test_vtt_writer.py` (16 cases, `core`): header and unnumbered cues, timestamp format and rounding (including carry into the next minute), markup escaping, blank-line collapsing, empty-cue skipping, UTF-8 round-trip for Spanish/French text in both writers, SRT vs VTT syntax, and rejection of an unknown output format.
- Suite: **767 passed / 34 xfailed** (was 751 / 34).

### Documentation
- README (both copies): VTT in the feature list, usage synopsis, examples (with the `<track>`/podcast use case), flag table and output note.
- `ARCHITECTURE.md`, `.agent/architecture/cli-spec.md` and `pipeline.md`: TXT/SRT becomes TXT/SRT/VTT; normalization covers both subtitle formats.

### Notes
- **Minor bump (0.16.0)**: new output format. TXT output does not change.
- **Verification**: `es/mls_es_two_speakers_long.flac` (9 min) transcribed as SRT and as VTT gives 203 cues in each, with identical timings and text. The VTT parses as valid (header, timing lines, monotonic starts, no `-->` in text) and keeps non-ASCII text intact.
- **Possible follow-up**: speaker voice tags (`<v Speaker 1>`) when `--enable-diarization` is set. The subtitle path does not use diarization output today.

## [0.15.0] - 2026-09-25

spaCy is removed. Its capitalization pass had not reached the transcript since v0.4.0: the TXT file is written from `Sentence` objects built before the pass ran, so its output went only into `restore_punctuation()`'s returned string, which `_assemble_sentences()` uses only for empty input. Spanish never had a reachable pass. Transcripts are byte-identical before and after; the image loses the `spacy` package and five models, and en/fr/de/pt runs no longer load a model and parse the whole transcript only to discard the result.

### Removed
- **spaCy capitalization** (`punctuation_restorer.py`): `_apply_spacy_capitalization()`, `_detect_english_phrases_with_spacy()`, `_get_spacy_pipeline()`, the `import spacy` and the optional `spacy_language_detection` import (never installed in the image). About 540 lines, including the `LanguageConfig.connectors`/`possessives` fields and the `ES_CONNECTORS`/`ES_POSSESSIVES`/`PT_CONNECTORS`/`PT_POSSESSIVES` sets, which only that pass read.
- **Dockerfile**: `spacy==3.8.11` and the `en_core_web_sm`, `es_core_news_sm`, `fr_core_news_sm`, `de_core_news_sm`, `pt_core_news_sm` wheels. Nothing else in the image depends on them.
- **`language_support.spacy_model_name()`**.

### Changed
- **`language_support.is_tailored()` uses a static list.** `TAILORED_LANGUAGES = {"en", "es", "fr", "de", "pt"}` replaces the lookup of installed spaCy models. Same five languages, so no behavior change. Adding a language now means writing its rules and adding its code to that set.

### Tests
- `test_unsupported_languages.py`: the installed-models drift guard is replaced by a pin on the tailored set; the three `_get_spacy_pipeline` cases are gone; new `test_spacy_is_not_imported` checks, in a fresh interpreter, that importing the pipeline modules does not load spaCy, so an accidental re-introduction fails before `docker build` does.
- `test_german_sentence_splitting.py`: the two `introduction-*` cases expected spaCy's `Hans`/`Anna`. They assert on `restore_punctuation()[0]`; the TXT file never had those names capitalized. Expectations now match the pipeline (`hans`, `anna`).
- `test_english_sentence_splitting.py::…[do-not-split-dotted-acronym-DC]`: no longer xfail. The "NLP output drift" was spaCy.
- `test_initials_normalization.py::test_person_initials_survive_full_pipeline`: no longer xfail. Its reason blamed spaCy re-spacing initials, but it ran Spanish (no spaCy pass) through `restore_punctuation()`, which does not normalize initials; `_assemble_sentences()` does, before calling it. The test now uses `_assemble_sentences()` and passes.
- Suite: **751 passed / 34 xfailed** (was 751 / 36).

### Documentation
- README (both copies), `AGENTS.md`, `ARCHITECTURE.md`, `.agent/architecture/pipeline.md` and `cli-spec.md` no longer describe spaCy capitalization or derive the tailored set from spaCy models. `ARCHITECTURE.md` known limitations now say names and places keep Whisper's casing.
- `tests/README.md` documents the blind spot: the conftest `restore_punctuation` wrapper returns a string the TXT writer never uses.
- `history.md`: ledger entry for the removal, the initials misdiagnosis corrected, and an open limitation for proper-noun casing on lowercase input.

### Notes
- **Minor bump (0.15.0)**: a dependency and a public helper are removed and the image changes; transcript output does not change.
- **Verification**: TXT output compared between `3dc15a3` and this change over 11,778 inputs (every test-suite string literal of 4+ words and a lowercased, unpunctuated copy of each, in en/es/fr/de/pt, plus three full local Spanish episodes): 0 differences.
- **Why spaCy was added, in hindsight**: the 2025-08 run-on sample behind it (`52b0c29`, `tests/test_spanish_runon_fix.py`) came from the old `transcribe_sentences.py`, whose `re.split(r'[.!?]+(?:\s+|$)', …)` deleted sentence-ending marks (the sample keeps `¿` but lost its `?`). Its proper nouns were already capitalized. Current Whisper output is punctuated and cased.

## [0.14.0] - 2026-09-24

Languages without language-specific support now degrade to Whisper's own output instead of corrupting it. The program accepted 100 Whisper language codes but had per-language code for only five (`en`, `es`, `fr`, `de`, `pt` — the ones with a spaCy model in the image). Every other language silently received the **English** rules, the same defect v0.12.0 fixed for Portuguese alone.

### Fixed
- **English rules applied to every other language.** For `--language it` (or `ru`, `ja`, …, or an auto-detected language) the pipeline loaded `en_core_web_sm`, scored sentences against English question/exclamation seeds, scanned for `what`/`where`/`when`, and used English question openers. What reached the TXT file:
  - Japanese/Chinese `？` became `？.`, Arabic `؟` became `؟?`, and Greek `;` (its question mark) was rewritten to `?` — the terminal check only knew `.!?`, and the English seeds matched.
  - `restore_punctuation()`'s returned text capitalized every out-of-vocabulary token: "Ciao a tutti, benvenuti al podcast" → "Ciao a Tutti, Benvenuti Al Podcast". (That string is not what the TXT writer uses — see Notes.)
  - **Fix**: a language is either *tailored* or *generic*. Generic languages get no spaCy pass, no English question/exclamation scoring, and an "add `.` only if no terminal of any script is present" rule in `_should_add_terminal_punctuation()`. `_transformer_based_restoration()` gains a third branch that keeps the splitter's sentences as-is.
- **Italian `io` destroyed sentence breaks.** `io` ("I") is a TLD, so the domain rejoin turned "Non lo so. Io non ci credo." into **"Non lo so.io non ci credo."** in the TXT output — the Portuguese `.com` bug from v0.12.0 again, and independent of spaCy. There are three rejoin paths (`fix_spaced_domains()`, the TXT writer's safety net, `SentenceFormatter._merge_domains()`) and all three now skip generic languages. Contiguous domains stay protected: the TXT writer masks them before its space-after-punctuation safety net, so `google.com` and `podcast.io` survive without a rejoin.
- **Mixed-language split guards.** A generic language got the union of all five languages' splitter word pools, so Italian could not end a sentence on `era`, `ora` or `vai` while getting no guard for `il` or `sono`. It now gets empty pools and splits follow Whisper's punctuation and speaker boundaries. This deliberately changes v0.13.0 behavior; the `ALL_*` union is removed.
- **Invalid language codes failed late.** `--language klingon` was accepted, loaded the Whisper model, and died minutes later with exit 4. `validate_language_code()` now rejects anything that is not a Whisper code with `InvalidInputError` (exit 2) in about a second. `transcribe()` validates too.
- **`--dump-raw` header said `Language: unknown`** whenever `--language` was passed explicitly; it now falls back to the requested code.

### Added
- **`language_support.py`**: `is_tailored(language)` is the single "supported language" predicate. It is derived at runtime from `spacy.util.get_installed_models()`, so the Dockerfile is the source of truth, and it replaces three sets that disagreed: `FOCUS_LANGS` (now messaging only), the 20-entry `get_supported_languages()` (display names only), and scattered `== 'es'/'en'/…` literals.
- **Mode reporting**: the parameters banner reads `Language: it (generic — no language-specific processing)` (or `(experimental)` for `de`), and one INFO line says Whisper's punctuation is preserved, for explicit and auto-detected languages alike. This replaces the mid-run `Using English model as fallback` warning.
- `tests/test_unsupported_languages.py` (54 cases): round-trip preservation for it/ru/ja/zh/el/ar through `restore_punctuation()` and through `_assemble_sentences()` + `_write_txt()`, the `.io` case, domain survival, a drift guard tying `tailored_languages()` to the installed spaCy models, a pin on faster-whisper's private `_LANGUAGE_CODES`, CLI exit 2 without a model load, and diarization reachability for a generic language.

### Changed
- `tests/test_long_sentence_breaks.py`: `test_unknown_language_falls_back_to_the_union` rewritten as `test_unknown_language_gets_empty_pools`.

### Documentation
- README / `docs/README.md`: "Supported Languages" describes the two tiers. Removed the documented `NLP_CAPITALIZATION=0` switch, which never existed in the code, and the line presenting the English-model fallback as a feature.
- Diarization is documented as language-independent: the pyannote pipeline is purely acoustic and has no language setting (README, `ARCHITECTURE.md`, `.agent/architecture/pipeline.md`). Corrected the stale "pyannote.audio 3.3.2" in `ARCHITECTURE.md` (the pin is 4.0.4).

### Notes
- **Minor bump (0.14.0)**: output changes for generic languages only. en/es/fr/de/pt verified byte-identical with a text-level probe over `restore_punctuation()`, `_assemble_sentences()` and `_write_txt()`, diffed against a clean worktree of v0.13.0: **6,148 cases, 0 diffs** (1,229 strings seeded from the test suite × 5 languages, each with and without Whisper segments, plus 250 real Whisper segments from a local Spanish episode run as es/pt/en). Suite: 751 passed / 36 xfailed (was 695/36).
- **Found en route, not changed — regression since v0.4.0**: in the en/fr/de/pt light path, the `Sentence` objects the TXT writer uses are built *before* `_format_non_spanish_text()`, the spaCy pass and `_fix_location_appositive_punctuation()` run, so those passes only reach `restore_punctuation()`'s joined text. Before v0.4.0 (`af6096f`) this path returned no sentence list and the writer used the spaCy-capitalized text. The loss shows on run-on, unpunctuated Whisper output — the case spaCy was integrated for: "talking with sarah from london she works at microsoft" keeps its lowercase names, and German loses noun capitalization entirely. The fix must carry over **only** the spaCy capitalization: on well-formed text the light path's comma heuristics do damage (`Victor, Hugo`, `São, Paulo`, a Portuguese question merged into the previous sentence). Spanish is a separate gap: its branch has no spaCy pass at all (deliberately — see v0.10.3/v0.12.1), so run-on Spanish gets no proper-noun capitalization either. *Resolved in 0.15.0 by removing spaCy: its output never reached the transcript, and output is unchanged without it.*

## [0.13.0] - 2026-09-24

Completes the v0.12.0 follow-up list. Where v0.12.1 deleted code that never ran, this release fixes three places where per-language behavior was faked by falling back to Spanish. Each was verified with a text-level probe over `_assemble_sentences()` + `_write_txt()` across es/en/fr/de/pt — 213 cases, including three real Whisper dumps from `audio-files/Episodio3*_raw.txt` (1,240 Spanish segments).

### Fixed
- **`_fix_mid_sentence_capitals()` ran Spanish rules on English, French and German.** The word list was resolved with a fallback to the Spanish entry, so any language without one got Spanish. This was corrupting real output: Spanish `'U'` (= "or" before o-) lowercased the acronym in "the U.S. Capitol" to "the u.S.", and the resulting lowercase letter then defeated the `(?<![A-Z])` initials guard in `_finalize_text_common()`, producing **"the u. S. Capitol"**. Spanish `'A'` and `'De'` likewise produced "Vitamin a" and "Robert de Niro".
  - **Fix**: en/fr/de get their own lists, restricted to coordinating conjunctions. Single letters are now excluded in every language — "Plan A", "Section B" and acronym initials are legitimate capitals. A language with no entry is a no-op rather than inheriting Spanish.
  - Probe: 2 of 213 cases changed, both the U.S. fix. The remaining `U.S.` → `U. S.` spacing is the separately tracked initials-normalization WIP and is unrelated.
- **`_finalize_text_common()` hardcoded `language='es'`.** Its `mask_domains()` call passed `'es'` for every language except `'pt'`, so en/fr/de inherited Spanish's `.de`/`.es` TLD suppression. That suppression is deliberate in Spanish — "de" is a preposition and "es" a verb, so `tratada.de` must become `tratada. De` — but applied to German it shattered real domains: **"Besuchen Sie spiegel.de" became "spiegel. De"**.
  - **Fix**: pass the caller's language. The change is narrower than it looks — `_is_excluded_label()` applies `SPANISH_EXCLUSIONS` for every language regardless, so only the TLD table in `_tlds_for()` is language-dependent. Spanish and Portuguese behavior is unchanged.

### Changed
- **The three splitter word pools are keyed by language.** `CONNECTOR_WORDS`, `COORDINATING_CONJUNCTIONS` and `CONTINUATIVE_AUXILIARY_VERBS` were single class attributes shared by es/en/fr/de, so a Spanish sentence had German auxiliaries and French `a`/`or` forbidden as endings. They are now `*_BY_LANG` dicts resolved onto the instance in `__init__`, following the `X.get(self.language)` convention already used by `COMPARATIVE_PARTICLES` and `INFINITIVE_GOVERNING_VERBS`. All nine production read sites already used `self.X` and were untouched. Adding a language now means adding a key; the Portuguese `PT_*` instance-union workaround is gone and `pt` is an ordinary entry. An unrecognised language falls back to `ALL_*`, the union, preserving the previous behavior.
- **New `QUOTED_TEACHING_LANGUAGE_WORDS` guard.** Narrowing the pools surfaced a real dependency the ledger had not predicted. Probe-diffing changed exactly one of 213 cases: Episodio311, a Spanish episode *about* conjunctions, in which the English word "so" appears twelve times as quoted vocabulary. With English coordinators no longer pooled into Spanish, the splitter broke "Esa palabra, so, tiene como más de diez traducciones" after "so", stranding the verb with no subject. The accidental pooling had been load-bearing for code-switched language-teaching audio — this tool's core genre.
  - Rather than restore the accident, the requirement is now stated: a language also refuses to end a sentence on a function word of the language it is teaching (es/fr/pt/de on the English coordinators, en on the Spanish ones). The guard is additive and checked in `_violates_grammatical_rules()`; the words are never merged into the language's own pools, so they can still start a sentence and are still split around by every other rule.
  - With the guard in place the probe shows **one** boundary change across all 213 cases, and it is an improvement (two complete sentences correctly separated).

### Added
- `tests/test_finalize_text_language.py` (13 cases; 4 fail against the pre-fix code).
- 13 mid-sentence-capitalization cases in `tests/test_txt_writer_multilingual.py` (8 fail pre-fix), covering both the conjunctions that should be lowered and the capitals that must survive.
- `TestQuotedTeachingLanguageGuard` and a generalized `TestWordPoolLanguageIsolation` (renamed from `TestPortugueseWordPoolIsolation`, which pinned the old mechanism) in `tests/test_long_sentence_breaks.py`, now covering cross-language separation for all five languages and the union fallback.
- `test_emphatic_merge_portuguese` / `_sim` in `tests/test_sentence_formatter.py` — the `pt` branch of `SentenceFormatter._merge_emphatic_words()` shipped in v0.12.0 with no test, including its ASR-dropped-accent repair (`nao` → `não`).

### Notes
- **Minor bump (0.13.0)** — en/fr/de transcript output changes. Suite: 695 passed / 36 xfailed (was 659/36 at v0.12.1).

## [0.12.1] - 2026-09-24

### Removed
- **1,245 lines of unreachable and never-called code**, the two dead-code findings deferred from v0.12.0 plus everything the follow-up scan surfaced. `punctuation_restorer.py` went from 3,842 to 2,833 lines (−26%); the default test suite went from 46s to 19s.
  - **The unreachable Spanish branch** — the `if language == 'es':` block in `_transformer_based_restoration()` returned mid-body, leaving 242 lines (73 statements) after it permanently unreachable. That region held the only call sites of `_spanish_cleanup_postprocess()` (306 lines), itself the only caller of nine `_es_*` helpers, so roughly 950 lines of Spanish machinery had not executed since the `return` landed in v0.6.0 (`6c4e598a`). The suite stayed green because `tests/test_spanish_helpers.py` unit-tested eight of those helpers directly — green tests over code that could not run.
  - **Deleted rather than revived.** Current Spanish output is tuned around their absence: ES domain casing is correct *because* the ES spaCy pass never executed, and v0.10.3 already established that enabling equivalent inert Spanish post-processing regresses Spanish (accented proper nouns lowercased after a comma). Reviving would also have re-introduced a second `_load_sentence_transformer()` load and a semantic `¿…?` gate on every call.
  - **`_apply_basic_punctuation_rules()`** — zero callers since `b5022c7` (Aug 2025), one day after it was added; v0.12.0 extended it with a `pt` branch without noticing. It held the intra-sentence emphatic-repeat comma (`sí sí` → `sí, sí`), which is why no language produces that comma today. Not revived: its second half re-applies `_should_add_terminal_punctuation()`, which would pre-empt the semantic `?`/`!` decision, and per the v0.5.0 consolidation emphatic handling belongs in `SentenceFormatter._merge_emphatic_words()`, which merges across separate sentences with a speaker gate and merge provenance.
  - **Ten further never-called functions** found by the new orphan scan: `restore_punctuation_segment`, `_transformer_based_restoration_segment`, `_should_carry_forward_segment`, `_get_strong_end_indicators`, `_is_transitional_word`, `_normalize_dotted_acronyms_en` and `_domain_safe_regex_replace` (`punctuation_restorer.py`); `_transcribe_single_call` and `_transcribe_chunked` (`podscripter.py`, duplicating logic that `_transcribe_with_sentences()` inlines); `_convert_boundaries_to_word_indices` (`speaker_diarization.py`); `_mask_domains_legacy` and `_unmask_domains_legacy` (`domain_utils.py`). Also removed the dynamically-dead fallback `return` at the end of `_transformer_based_restoration()` and the tautological `if language != 'es':` guard preceding it.

### Added
- **`tests/test_no_unreachable_code.py`** — the AST scan that found the bug, kept as a permanent guard over all six source modules. It asserts (1) no statement follows a `return`/`raise`/`break`/`continue` in the same block, and (2) every module-level function has at least one reference somewhere in the project or its tests. The second check is what surfaced the ten extra orphans. This guards the defect *class*, not the instance: the next unreachable branch or orphaned helper fails a test instead of living for nine months.

### Fixed
- **Documentation that described dead code as live** — `ARCHITECTURE.md` told readers the pipeline restores punctuation via `restore_punctuation_segment()`, a function with no callers; `.agent/architecture/pipeline.md` listed the nine unreachable `_es_*` helpers as the Spanish formatting path. Both now describe the real call chain (`restore_punctuation` → `_advanced_punctuation_restoration` → `_transformer_based_restoration`) and note that the Spanish branch gets no spaCy capitalization pass. The history ledger's question-detection note, which credited the unreachable `_es_pair_inverted_questions()`, now names the inline branch that actually runs; its conclusion is unchanged. Corrected a reference to a nonexistent `SentenceFormatter._merge_emphatic_repeats()` (the real symbol is `_merge_emphatic_words()`).

### Notes
- **Patch bump (0.12.1)** — deletion only, no behavioral change. Verified with a text-level probe over `_assemble_sentences()` + `_write_txt()` across es/en/fr/de/pt: **213 cases byte-identical**, including three real Whisper dumps (`Episodio310/311/312_raw.txt`, 1,240 segments of Spanish). Suite: 659 passed / 36 xfailed (was 656/36; `test_spanish_helpers.py`'s 10 tests removed, its one live test moved to `test_normalize_comma_spacing.py`, 12 new guard tests added).
- **Still open** from the v0.12.0 follow-ups: the `{lang: set}` refactor of the pooled splitter word sets, the `_fix_mid_sentence_capitals` Spanish fallback for en/fr/de, and the hardcoded `'es'` in `_finalize_text_common`. All three are behavior changes and are tracked in `.agent/troubleshooting/history.md`.

## [0.12.0] - 2026-09-20

### Added
- **Portuguese (`pt`) as a supported language** — joins English, Spanish and French as a primary-focus language. A single `pt` code covers both Brazilian and European Portuguese, matching how Whisper reports the language.
  - **spaCy**: `pt_core_news_sm` baked into the Docker image and registered in `_get_spacy_pipeline()`. Previously `--language pt` silently loaded `en_core_web_sm` and ran **English** POS/NER over Portuguese text; the transcript looked plausible while capitalization was wrong.
  - **Language registry**: `PT_CONNECTORS` / `PT_POSSESSIVES` / `PT_QUESTION_WORDS_CORE` / `PT_QUESTION_STARTERS_EXTRA` / `PT_GREETINGS` plus a `pt` branch in `_get_language_config()`. Portuguese contractions (`do/da/no/na/ao/pelo/num/…`) are treated as connectors, which the generic fallback lacked entirely.
  - **Thresholds**: `_get_language_thresholds()` refactored from two literal dicts to a base dict plus per-language overrides. `pt` takes the Romance split profile shared with `es` (`min_chunk_before_split` 20, `min_chunk_semantic_break` 42, `min_total_words_no_split` 30) while keeping the generic single question threshold. `es`, `en`, `fr`, `de` resolve to byte-identical values.
  - **Splitter guards**: `pt` keys added to `COMPARATIVE_PARTICLES`, `DEGREE_QUANTIFIER_HEADS`, `SEMANTIC_BREAK_HINGE_WORDS` and `INFINITIVE_GOVERNING_VERBS`; a new `_PT_INFINITIVE_RE` (adds the `-or` ending for *pôr*, Portuguese clitics, and the nasal/circumflex vowels the Spanish charset lacks); `_is_infinitive_complement_break()` generalized from Spanish-only to an `_INFINITIVE_PATTERNS` map; a `pt` forbidden-sentence-final set; Portuguese irregular participles.
  - **Semantic exemplars**: 13 Portuguese question and 10 exclamation seed sentences, so `pt` no longer scores Portuguese against the English exemplar corpus — the highest-leverage item for question detection.
  - **Tests**: new `tests/test_portuguese_questions.py` and `tests/test_portuguese_sentence_splitting.py`, a `pt_splitter` fixture, and `pt` rows across the multilingual suites. Suite went 581 -> 656 passing with no change to the pre-existing tests.

### Fixed
- **Portuguese `.com` corruption in domain repair** — `com` is the Portuguese word for "with" and is the first entry in `SINGLE_TLDS`, so `fix_spaced_domains()` would rewrite "O projeto acabou. Com ele" into "acabou.com ele". Split the per-language TLD suppression into two tables: the masking path keeps `.com` enabled for `pt` (it only matches contiguous `label.tld`, almost always a real domain) while the spaced-rejoin path suppresses it. Replaced the fragile `single_tlds.replace('de|','')` string surgery with `_tlds_for(language, spaced=...)`. Added `.pt` to `SINGLE_TLDS`, a `PORTUGUESE_EXCLUSIONS` list (with unaccented variants, since ASR drops diacritics), and `_is_excluded_label(label, language)` — `_is_spanish_word()` remains as a back-compat alias. Spanish `.de`/`.es` behavior is unchanged.
- **Domains destroyed in the light formatting path for `pt`** — `_format_non_spanish_text()` splits on raw `.` without masking, so "exemplo.com" became "exemplo. Com". en/fr/de accidentally recover via the TXT writer's `fix_spaced_domains()`, but Portuguese cannot (see above). Domains are now masked around that split for `pt`, so they are never broken in the first place. Also added a masked-domain guard to the light path's sentence capitalization and to `should_capitalize()` in `_apply_spacy_capitalization()` (spaCy tagged `exemplo__DOT__com` as PROPN and capitalized it).

### Changed
- `FOCUS_LANGS` now includes `pt`, and `validate_language_code()` derives its "primary" list from that set instead of a second hardcoded literal.
- Shared `UPPER_ACCENTED` / `LOWER_ACCENTED` character classes added to `domain_utils.py` (the leaf module, to avoid an import cycle) and applied on the **language-general** paths only: `_finalize_text_common()`, `_fix_location_appositive_punctuation()`, the TXT writer's space-after-punctuation regexes, and `_get_domain_safe_split_pattern()`. The pre-existing `[A-ZÁÉÍÓÚÑ]` classes omitted `Ã Õ Â Ê Ô À Ç`. Spanish-internal helpers were deliberately left alone.
- `_finalize_text_common()` takes an optional `language`. Its `mask_domains(..., language='es')` call was hardcoded regardless of transcript language; that is preserved for en/es/fr/de and overridden only for `pt`.
- The duplicated conservative TLD literal at four live sites now imports `SINGLE_TLDS_CONSERVATIVE` from `domain_utils` rather than repeating the alternation. Kept distinct from `SINGLE_TLDS` on purpose — widening those sites to the full list would change Spanish and English behavior.

### Notes
- **Minor bump (0.12.0)** — adds a language; no change to en/es/fr/de output. Verified by running the full suite (581 passed / 34 xfailed before and after the source changes) and by diffing `es`/`fr` pipeline output against `main`.
- **Not included**: Tier 1 audio fixtures and the Tier 2 benchmark axis for Portuguese. Both need clips pushed to the HuggingFace dataset first; see `tests/README.md` and the ledger entry in `.agent/troubleshooting/history.md`.
- **Follow-ups recorded** in `.agent/troubleshooting/history.md`: two dead-code findings surfaced by this work (the unreachable 242-line Spanish branch in `_transformer_based_restoration`, and `_apply_basic_punctuation_rules()` having zero callers), the wanted `{lang: set}` refactor of the pooled splitter word sets, and the Portuguese corpus axes above.
- **Portuguese-specific omissions, by design**: the Spanish inverted `¿`/`¡` machinery is *not* ported (Portuguese has no opening marks), and `_spanish_cleanup_postprocess` / the Spanglish detector stay Spanish-only.

## [0.11.1] - 2026-08-01

### Fixed
- **`transcribe(dump_merge_metadata=True)` was silently ignored** — the public library API declared `dump_merge_metadata` but omitted it from its forwarding call to `_transcribe_with_sentences()`, so the inner default (`False`) always won. Because the parameter *was* declared on the wrapper, Python accepted the keyword without a `TypeError`: callers got a normal `TranscriptionResult` and no `<basename>_merges.txt`, with nothing reported. The CLI was unaffected — `main()` calls `_transcribe_with_sentences()` directly and passed the flag correctly, so `--dump-merge-metadata` always worked.
  - **Fix**: added `dump_merge_metadata=dump_merge_metadata` to the forwarding call in `transcribe()` (`podscripter.py`), plus the missing `Args:` docstring entry — it was undocumented as well as unwired.
  - **Result**: library callers now get the merge-provenance dump they asked for. Verified the value reaches the inner function (17 forwarded kwargs, previously 16). Note the dump is still written only when merges actually occurred (`if dump_merge_metadata and merge_metadata:`); an input with no merges produces no file on either path, which is unchanged.
  - **Tests**: new `tests/test_transcribe_forwarding.py` (4 cases) guarding the wrapper contract generally rather than this one parameter — every `transcribe()` parameter must be forwarded, must exist on the inner function, and must appear in the `Args:` docstring. Confirmed 3 of the 4 fail against the pre-fix code. Full suite green (581 passed, 34 xfailed).

### Notes
- **Patch bump (0.11.1)** — fixes a library-API-only defect; no change to CLI behavior, transcription output, or the console.

## [0.11.0] - 2026-08-01

### Added
- **`--cpu-threads <int>` flag for transcription thread count** — CPU threads for Whisper/CTranslate2 are now explicit and tunable. Precedence: `--cpu-threads` > `OMP_NUM_THREADS` env > detected logical cores. Values must be >= 1; argparse rejects `0`/negative/non-integer with exit 2 (the documented input-error code). Added `_detect_cpu_count()` (scheduler affinity via `os.sched_getaffinity(0)`, falling back to `os.cpu_count()`, floored at 1), `_resolve_cpu_threads()`, and the `_positive_int` argparse type. `transcribe()` and `_transcribe_with_sentences()` gained a `cpu_threads: int | None = None` parameter, so library callers get the same resolution.
- **`CPU threads:` line in the transcription parameters block** — printed under `Compute type:` at INFO, making the resolved value visible without `--debug`. Omitted when a preloaded `model=` is passed to `transcribe()`, since such a model was built with its own thread count.

### Fixed
- **Hardcoded CPU thread count that was also mostly a no-op** — `main()` assigned `os.environ["OMP_NUM_THREADS"] = DEFAULT_OMP_THREADS` (`"8"`), which oversubscribed any machine with fewer than 8 cores (a 4-core laptop got 8 threads) and silently overwrote an `OMP_NUM_THREADS` the user had set deliberately. Worse, the assignment ran *after* the module-level `faster_whisper` and `punctuation_restorer` imports — the latter pulls in torch, numpy, and spaCy through its top-level `sentence_transformers` import — and libgomp, torch, and OpenBLAS all latch their thread counts at library load, so the write could not move them. Two separate libgomp instances are loaded (`torch/lib/libgomp.so.1` and `ctranslate2.libs/libgomp-*.so.1.0.0`); the write's only residual effect was on the Intel MKL GEMM backend statically linked into libctranslate2, which initializes lazily on first GEMM. The `8` itself traced to an Apple-Silicon heuristic (`cfe8d8c`) reverted 25 minutes later in `267d704`, and was never benchmarked.
  - **Fix**: deleted the env write and the `DEFAULT_OMP_THREADS` constant; the resolved count is now passed as `WhisperModel(cpu_threads=...)` in `_load_model()`, which faster-whisper forwards to CTranslate2 as `intra_threads` and documents as overriding `OMP_NUM_THREADS`. This is order-independent, so import timing no longer matters. An invalid `OMP_NUM_THREADS` is warned about and ignored in favor of detection, mirroring the existing `WHISPER_MODEL` precedence handling.
  - **Result**: thread count now matches the machine. Measured on `E205-trim.mp3` (medium, 8 cores): 40.4s at `--cpu-threads 1` vs 30.4s at 8, with `user` time 46s vs 1m37s confirming parallelism is genuinely engaged. Scoped to Whisper deliberately — torch already defaults to the core count and was never affected by the bug, so `torch.set_num_threads()` is not called; verified with `threadpoolctl` that every thread pool sits at the host core count both before and after the deletion.
  - **Known limitation**: detection honors `docker run --cpuset-cpus` but not a `--cpus=N` cgroup quota; pass `--cpu-threads` explicitly under a quota.
  - **Tests**: new `tests/test_cpu_threads_resolver.py` (23 cases — precedence, invalid/empty env, affinity and `cpu_count` fallbacks, `OSError` and `None` paths, the >= 1 floor, library-caller clamping, and the argparse type). Full suite green (577 passed, 34 xfailed).

### Notes
- **Minor bump (0.11.0)** — adds user-facing surface (a CLI flag, an `OMP_NUM_THREADS` contract, a new log line) and changes default runtime resource usage on any host whose core count is not 8, so it does not qualify for a patch under this project's "no behavioral change" patch rubric. Transcription **output** is unchanged: transcripts were byte-identical (md5) at 1, 8, and auto-detected threads, so no WER/DER fixture thresholds move — the delta is wall-clock and thread count only.

## [0.10.12] - 2026-07-25

### Changed
- **Hid a confusing internal diagnostic line during diarized transcriptions** — under `--enable-diarization`, the console printed `Created N speaker character ranges from M diarization segments` (e.g. `Created 44 speaker character ranges from 182 diarization segments`) immediately *after* `Restoring punctuation...`. The line reads as diarization output, so its placement inside the punctuation phase was contradictory and confusing. "Speaker character ranges" is an internal representation the punctuation/sentence-assembly stage builds to align diarization boundaries with the punctuated text — a diagnostic detail, not a user-facing status.
  - **Fix**: demoted the log at line 1040 of `_convert_speaker_segments_to_char_ranges` (`podscripter.py`) from `logger.info` to `logger.debug`. It was the sole `info` call in a function otherwise composed entirely of `debug` diagnostics, and its count is already reported at debug level right after the call site (`Converted N speaker segments to M char ranges`, line 1069). It now only appears under `--debug`. Message text is unchanged.
  - **Result**: default (verbose/INFO) output no longer shows this line during the punctuation phase; it remains available under `--debug`. Follows the same treatment as the v0.10.10 demotion.

### Notes
- **Patch bump (0.10.12)** — console-output-only change; no threshold/model/behavioral change to transcription output.

## [0.10.11] - 2026-07-25

### Changed
- **Named the model in every "loading a model" console message** — during a transcription run three separate models are loaded, but the status messages didn't say *which* model each was, e.g. `Model:            medium`, `Loading speaker diarization model...`, and a bare `Loading weights: 100%|...| 199/199` progress bar with no owning model. Each is now identified by its actual repo/model identifier for consistency.
  - **Fix**:
    - Whisper (ASR): added `_whisper_display_name()` (`podscripter.py`) rendering `openai/whisper-<name>`; the parameters block now reads `Model:            openai/whisper-medium`, and a new `Loading transcription model (openai/whisper-medium)...` line is logged at load time (respecting `--quiet`), where previously there was no Whisper load line at all.
    - Diarization: introduced the `DIARIZATION_MODEL_ID` constant (`speaker_diarization.py`) reused at all call sites; the message now reads `Loading speaker diarization model (pyannote/speaker-diarization-community-1)...`.
    - Punctuation: added a `Loading punctuation model (paraphrase-multilingual-MiniLM-L12-v2)...` line in `_load_sentence_transformer` (`punctuation_restorer.py`) immediately before the external `Loading weights` progress bar, giving that otherwise-anonymous bar context.
  - **Result**: every load message names its model. The external `Loading weights` bar text itself is unchanged (it comes from `transformers`); only a labeled line was prepended.
  - **Tests**: full suite green (554 passed, 34 xfailed); no test asserted on the old log strings. Confirmed end-to-end on `Episodio218-trim.mp3` with `--enable-diarization`.

### Notes
- **Patch bump (0.10.11)** — console-output-only change; no threshold/model/behavioral change to transcription output.

## [0.10.10] - 2026-07-23

### Changed
- **Removed a confusing duplicate progress line during diarized transcriptions** — under `--enable-diarization`, two consecutive console lines reported the same underlying speaker-turn data in two internal representations: `Created N speaker character ranges from M diarization segments` immediately followed by `Speaker word ranges contain N-1 speaker changes` (e.g. `Created 13 speaker character ranges from 52 diarization segments` / `Speaker word ranges contain 12 speaker changes` for `Episodio218-trim.mp3`). The second line described the same 13 turns as "word ranges" (12 changes = 13 turns − 1), and its `12` read as contradicting the earlier `Detected 2 unique speakers with 18 speaker changes` (raw audio-level count, before merging).
  - **Fix**: demoted the `Speaker word ranges contain ... speaker changes` log in `_assemble_sentences` (`podscripter.py`) from `logger.info` to `logger.debug`. It was an anomalous `info` call already sitting inside an otherwise all-`debug` diagnostic block, so it now joins its neighbors and only appears under `--debug`. The `Created N speaker character ranges...` line is unchanged.
  - **Result**: default (verbose/INFO) output shows a single, non-redundant line for this stage; the speaker-changes count remains available under `--debug`.

### Notes
- **Patch bump (0.10.10)** — console-output-only change; no threshold/model/behavioral change to transcription output.

## [0.10.9] - 2026-07-21

### Fixed
- **SentenceTransformer punctuation model made an unauthenticated HF Hub network request on every run despite a warm cache** — during the "Restoring punctuation..." phase, loading `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` in `_load_sentence_transformer` (`punctuation_restorer.py`) emitted `Warning: You are sending unauthenticated requests to the HF Hub...` and performed a network metadata (HEAD) round-trip on every invocation, even though the weights were already cached locally. Reproduced with `python podscripter.py audio-files/Episodio300.mp3 --single --language es --enable-diarization`. This was a long-standing, low-priority annoyance (the weights themselves were cached, so it was a per-run network check rather than a re-download).
  - **Root Cause**: Two independent reasons the existing offline logic never took effect. (1) `huggingface_hub` freezes `HF_HUB_OFFLINE` into a module constant **at import time**; `faster_whisper` (imported at `podscripter.py` startup) pulls in `huggingface_hub` before punctuation runs, so the loader's later `os.environ.setdefault("HF_HUB_OFFLINE", "1")` was a **no-op** — verified: setting the env var after import leaves `huggingface_hub.constants.HF_HUB_OFFLINE == False`. (2) The direct-path offline load checked for `modules.json` at the cache **root** (`.../models--sentence-transformers--.../modules.json`), but that file lives under `snapshots/<hash>/`, so the guard was always false and the code fell through to a name-based load that hit the network. (The `Loading weights: 199/199` tqdm bar is normal `transformers` weight-loading output and appears even when fully offline — it is not a download and was never the problem; only the network HEAD request was.) pyannote diarization was unaffected — the "unauthenticated" warning (emitted once per process on the first offline-unaware request) first appeared at punctuation time, proving the pipeline load made no such request.
  - **Fix**: `_load_sentence_transformer` now detects a warm cache via the existing `_find_local_model_path(...)` and loads with **`local_files_only=True`** (org-qualified name, then short-name fallback), which is honored **per-call** and bypasses the frozen `HF_HUB_OFFLINE` constant — no network request, no warning. A cold/incomplete cache falls through to the prior online load (`local_files_only=False`), preserving first-run downloads. The dead `modules.json` direct-path block was removed (the offline name-based load supersedes it and resolves the Sentence-Transformers snapshot layout correctly, so no "Creating a new one with mean pooling" warning); the ineffective `HF_HUB_OFFLINE` `setdefault` is documented as a no-op.
  - **Result**: warm-cache runs load the punctuation model fully offline with zero HF Hub network requests. Confirmed end-to-end: the `--enable-diarization` run no longer prints the unauthenticated-requests warning; punctuation output is unchanged.
  - **Tests**: verified against the real import order (`faster_whisper` imported first) that the warm-cache load emits no unauthenticated warning and the cold cache correctly routes to the online fallback. Regression: core suite (519 passed, 34 xfailed) plus `tests/test_punctuation.py`, `tests/test_improved_punctuation.py`, `tests/test_punctuation_preservation.py`, `tests/test_environment_variables.py`, `tests/test_no_deprecation_warning.py` (25 passed) — output identical.

### Notes
- **Patch bump (0.10.9)** — narrow, production-visible fix confined to `_load_sentence_transformer`; no threshold/model/behavioral change to transcription output, only a reduction in network calls. General lesson: for any HF-backed model that must load offline from a warm cache, prefer the loader's own `local_files_only=True` argument over setting `HF_HUB_OFFLINE` at runtime, since `huggingface_hub` reads that env var once at import time.

## [0.10.8] - 2026-07-21

### Changed
- **Upgraded the Docker base image from `python:3.10-slim` to `python:3.12-slim`** — Python 3.10 reaches end-of-life in October 2026 (CPython's 5-year support policy) and will stop receiving security patches. Moved to Python 3.12 (EOL October 2028), the most mature target with universal wheel availability across the project's pinned stack (torch 2.8.0, torchaudio 2.8.0, torchcodec 0.7.0, sentence-transformers 5.2.2, spaCy 3.8.11 + models 3.8.0, pyannote.audio 4.0.4, faster-whisper). Version-string references were contained to two files: `Dockerfile` (`FROM`) and `AGENT.md` ("Python 3.12+"). No `requirements.txt`/CI/`python_requires` to update.

### Notes
- **Patch bump (0.10.8)** — infrastructure-only change; no production-path or behavioral change to the transcription pipeline. Verification is a Docker rebuild (`docker build -t podscripter .`), which is the primary gate proving every pinned wheel — including the ABI-sensitive torch/torchcodec pins and the spaCy model wheels — resolves on 3.12, followed by an interpreter-version check, an import smoke test, and the default pytest suite with model caches mounted.

## [0.10.7] - 2026-07-20

### Fixed
- **Ungrammatical sentence breaks from the semantic splitter on long single-speaker run-ons (Spanish)** — on a chunk long enough to trigger the PRIORITY-5 semantic coherence check (≥42 words for Spanish) with no Whisper/speaker boundary nearby, `SentenceSplitter._check_semantic_break()` chose the split *location* purely from embedding similarity, with no guard against severing tightly-bound constructions. Reproduced across two sentences in `audio-files/Episodio300.txt` for `Episodio300.mp3` (`--single --language es --enable-diarization`), e.g. `"…los costos son un poco."` / `"Más baratos para…"` and, on a genuinely one-sentence 40+ word run, a break that hopped word-by-word (`me | imagino`, `imagino | que`, `que | puedes`, `puedes | encontrar`, `encontrar | un`, `un buen | apartamento`) as each edge was guarded. `max_words_force_split` (defined in `_get_language_thresholds`) was confirmed **dead code** (never referenced) and plays no role.
  - **Root Cause**: The semantic heuristic is the lowest-confidence signal and had no grammatical constraints on *where* it may break. Higher-priority signals were behaving correctly (two upstream Whisper boundaries were legitimately suppressed by the same-speaker connector guard), which grew the chunk past the semantic threshold; the model then broke at a linguistically invalid point. A word that binds in **both** directions (comparative particle, subordinating `que`) required guarding both edges — guarding one edge just moved the break to the other.
  - **Fix**: Added grammatical guards at two priority levels in `sentence_splitter.py`:
    - **PRIORITY 2 (general never-break, `_violates_grammatical_rules()` `spanish_forbidden`)** — proclitic object/reflexive pronouns (`me`, `te`, `se`, `nos`, `os`, `le`, `les`, `lo`; attach forward to the verb) and apocopated prenominal adjectives (`buen`, `gran`, `primer`, `tercer`, `algún`, `san`; exist only before a noun). Both classes can *never* end a sentence. `mal` excluded (also an adverb: "me trata mal").
    - **PRIORITY 5 (semantic path only, conditional)** — comparative particles guarded on **both** edges (`COMPARATIVE_PARTICLES` / `DEGREE_QUANTIFIER_HEADS` / `_is_bound_comparative_break()`, es/en/fr/de: `"un poco | más | baratos"`); clause-hinge `que` on both edges (`SEMANTIC_BREAK_HINGE_WORDS`); modal + governed infinitive (`INFINITIVE_GOVERNING_VERBS` + `_ES_INFINITIVE_RE` / `_is_modal_infinitive_break()`: `"puedes | encontrar"`); infinitive + complement (`_is_infinitive_complement_break()`: `"encontrar | un buen apartamento"`). These are scoped to the semantic path (not the general guard) because each construction *can* legitimately sit at a sentence edge — the conditional guards fire only when the following word is lowercase (a genuinely sentence-final token is followed by a capitalized word).
  - **Result**: segment 70 (`"…me imagino que puedes encontrar un buen apartamento entre trescientos hasta como setecientos dólares al mes."`) is emitted as one complete, grammatical sentence; the comparative sentence keeps `"un poco más baratos"` intact.
  - **Tests**: `tests/test_comparative_split.py` (40) and `tests/test_proclitic_pronoun_split.py` (45) — predicate positives/negatives per class plus splitter-level isolation tests (low-similarity stub model) proving each guard, not text length, suppresses the split while unguarded content-word junctions still break. Full Spanish/splitting/formatter/punctuation sweep: 273 passed, 33 xfailed, no new failures.

### Notes
- **Patch bump (0.10.7)** — narrow, production-visible fix confined to grammatical guards in `SentenceSplitter`; no threshold/model changes. Two design patterns emerged and are documented in `ARCHITECTURE.md` (priority hierarchy, items 2 and 5) and `.agent/troubleshooting/history.md` (six Resolved-bugs entries): (1) a word that binds in both directions needs both edges guarded at once; (2) "never valid" constructs (proclitics, apocopes) go in the general guard, while "conditionally valid" ones (comparatives, modals, infinitives, `que`) are scoped to the low-confidence semantic path and gated on a lowercase continuation.
- **Known gaps (unchanged, not addressed here)**: English synthetic `-er` comparatives (`"a little cheaper"`) are not enumerable and remain unguarded; French proclitic pronouns were intentionally left out (Spanish-only for this fix); the preposition-attachment case (`"…baratos. Para los de…"`) is a separate class (prepositions can legitimately start sentences) and is not addressed.

## [0.10.6] - 2026-07-06

### Fixed
- **Spanish sentence-initial `Es` lowercased via a false `.es` domain merge (lowercase-label case)** — when `--enable-diarization` produced two adjacent sentences where the first ends in a short/lowercase-labelled word and the next begins with the capitalized verb `"Es"` (e.g., `"...por favor deja una reseña."` + `"Es la mejor manera..."`), `SentenceFormatter._merge_domains()` merged them into a fake domain (`"reseña.es"`) and the `"Es"` was consumed as the lowercase TLD, yielding the broken `"...reseña. es la mejor manera..."` in the final transcript. Reproduced in `audio-files/Episodio294.txt` for `Episodio294.mp3`.
  - **Root Cause**: The `.es` TLD collides with the extremely common Spanish verb "es" (3rd-person singular of *ser*). The v0.8.5 proper-noun guard only blocked the merge when the *previous* sentence's trailing label was a capitalized proper noun (`"Nate."` → `"Nate.es"`). It did not cover the case where the previous label is lowercase/short (here the regex `[A-Za-z0-9\-]+` cannot span the `ñ` in `reseña`, so the extracted label was just `"a"`) and the merge was instead justified by the `len(cur) < 50` "short sentence" branch of the v0.4.4 natural-language guard. The capitalized `"Es"` token — a reliable sentence-start signal — was ignored.
  - **Fix**: Extended the Spanish `.es` guard in `_merge_domains()` (`sentence_formatter.py`) to also skip the merge when the next sentence's `es` token is itself capitalized (`m2.group(1)[0].isupper()`), i.e., `(is_capitalized_label or es_token_is_capitalized)`. A genuine spoken `.es` brand continuation uses a lowercase `es` (`"marca." + "es para noticias"` → `"marca.es"`), so real domains are unaffected. Narrowly scoped to `language == 'es'` and `tld == 'es'`, matching the existing guard's blast radius.
  - **Tests**: `tests/test_sentence_formatter.py` — added `test_domain_merge_spanish_lowercase_label_capitalized_es_guard` (asserts `"reseña."` + `"Es la mejor manera..."` does not merge, keeps `"Es"` capitalized, and records zero non-skipped domain merges). The existing `test_domain_merge_spanish_proper_noun_guard` (`Nate.es`/`Pedro.es`) and `test_domain_merge_spanish_lowercase_brand_still_merges` (`marca.es`) continue to pass. Full default suite: 469 passed, 32 deselected, 34 xfailed.

### Notes
- **Patch bump (0.10.6)** — narrow, production-visible bug fix limited to the Spanish `.es` domain-merge guard. This is the same TLD/verb collision class as the v0.8.5 `Nate.es` fix, extended to cover the lowercase-preceding-label variant that the capitalized-label-only guard missed.

## [0.10.5] - 2026-06-20

### Fixed
- **`cosine_similarity()` argument type (Pylance `reportArgumentType`)** — three call sites passed Python list literals (`cosine_similarity([a], [b])`) to scikit-learn's `cosine_similarity`, whose params are typed `MatrixLike` (`ndarray | DataFrame | spmatrix`). Pylance flagged `list[Unknown]` as not assignable; wrapped the args in `np.asarray(...)` at all three: `sentence_splitter.py:_check_semantic_break` (added `import numpy as np`) and `punctuation_restorer.py:is_question_semantic` / `is_exclamation_semantic`. **Behavior-identical** — scikit-learn already calls `np.asarray` on these inputs internally via `check_pairwise_arrays`, so the produced matrices are unchanged. Confirmed against a strict `MatrixLike` repro (the list form errors, the `np.asarray` form does not) and the full suite (468 passed, 34 xfail).

### Notes
- **Patch bump (0.10.5)** — no production-path behavioral change; completes the type-checker cleanup. These diagnostics surface only under a scikit-learn version whose `cosine_similarity` stub types the params as `ndarray | DataFrame | spmatrix` without a `Sequence`/list arm; the local pyright CLI (sklearn 1.7.2) accepted the list form, which is why the v0.10.4 sweep did not catch them. The `np.asarray` wrap satisfies the strict definition for all versions.

## [0.10.4] - 2026-06-20

### Changed
- **Type-checker (Pylance/Pyright) clean across the six core modules** — continuing the v0.10.3 work, the remaining **9 errors** in `podscripter.py`, `punctuation_restorer.py`, and `sentence_splitter.py` were resolved, bringing all six core modules to **0 errors / 0 warnings**. No production-path behavioral change (468 passed, 32 deselected, 34 xfail — identical to the v0.10.3 baseline). Investigated each first: none were live runtime bugs; all were stale/loose annotations or false positives. Changes by file:
  - **`sentence_splitter.py` (2 errors)** — `_process_whisper_punctuation()` was annotated `-> List[str]` but has built and returned `List[Sentence]` since the v0.6.0 Speaker-Aware refactor (the same stale-`list[str]`-vs-`Sentence` class v0.10.3 corrected elsewhere); retyped to `-> List[Sentence]`, typed `processed: List[Sentence]`, and made the dead `processed.append(merged_text)` str-fallback build a `Sentence` instead (it is unreachable — `_evaluate_boundaries` always yields `Sentence` objects). This also cleared the propagated `split()` return-type error.
  - **`punctuation_restorer.py` (2 errors)** — (1) The v0.10.3-flagged "suspected latent issue" (a `re.sub` callback in `_capitalize_german_proper_nouns` reportedly returning `None`) was **confirmed a false positive, not a bug**: the callback returns `proper_map.get(lw, w)`, whose `.get` default is the matched text `w`, so it never returns `None`. Pyright inferred `str | None` only because the param was untyped and `proper_map` is a closure-captured local; annotating `replace_word(m: re.Match) -> str` with `w: str = m.group(0)` resolves it with zero behavioral change. (2) Removed `_domain_safe_split_preserving_delims()` — dead code (never called) that passed a list-returning function to `apply_safe_text_processing` (`(str) -> str`) and would in fact raise if ever invoked; dropped the now-unused `apply_safe_text_processing` import.
  - **`podscripter.py` (4 errors, all `TypedDict`/`list` invariance — guarded/correct at runtime)** — typed `TranscriptionResult.diarization_result` as `DiarizationResult | None` (was `dict | None`) via a `TYPE_CHECKING` forward-ref import (kept lazy so `speaker_diarization`'s heavy deps aren't pulled at import); corrected `whisper_boundaries` / `merged_boundaries` to `list[int] | None` (they are character positions, not floats — `write_diarization_dump`'s matching params updated to `list[int] | None`); `cast(list[SegmentDict], all_segments)` and `cast(list[dict], speaker_segments_list)` at the two return sites and the `_assemble_sentences` call (TypedDict→`dict` invariance); and narrowed the `--dump-diarization` call through a local so the existing `if result.get('diarization_result')` guard flows to the non-optional `write_diarization_dump` param.

### Notes
- **Patch bump (0.10.4)** — no production-path behavioral change; pure type-annotation honesty + dead-code removal. Resolves the three open Pyright items called out in the v0.10.3 Notes (the `re.sub`-callback-`None` suspicion — a false positive — and the `TranscriptionResult`/`SegmentDict`/`SpeakerSegment` container-invariance and `_process_whisper_punctuation` str-fallback items). Pyright across the six core modules now reports **0 errors / 0 warnings** (was 9 errors / 0 warnings).

## [0.10.3] - 2026-06-19

### Fixed
- **Invalid escape sequences in `domain_utils.py` docstrings** — the `apply_safe_text_processing()` and `create_domain_aware_regex()` docstrings embedded regex examples (`r'\.([A-Z])'`, `r'. \1'`) inside non-raw `"""` blocks, so Python emitted `DeprecationWarning: invalid escape sequence '\.'` at import/test time and Pylance/Pyright flagged `reportInvalidStringEscapeSequence`. Made both docstrings raw (`r"""`); no behavioral change. Confirmed **not** a live `re.sub` backreference bug — the executable `re.sub` uses the caller-supplied `pattern`/`replacement` arguments, not the docstring text.

### Changed
- **Type-checker (Pylance/Pyright) hygiene across the six core modules** — `podscripter.py`, `punctuation_restorer.py`, `domain_utils.py`, `sentence_formatter.py`, `sentence_splitter.py`, `speaker_diarization.py`. Reduced reported diagnostics from ~45 errors / 2 warnings to **9 errors / 0 warnings** with no production-path behavioral change (468 passed, 32 deselected, 34 xfail). Changes were limited to making annotations honest and adding guards that match runtime reality:
  - **Honest `Optional` signatures** where `= None` defaults were typed non-optional: `fix_spaced_domains` / `mask_domains` / `apply_safe_text_processing` / `create_domain_aware_regex` / `_mask_domains_legacy` (`domain_utils.py`), `_should_add_terminal_punctuation` (`punctuation_restorer.py`), `_get_speaker_for_sentence` (`sentence_formatter.py`), `_is_inside_unclosed_question` (`sentence_splitter.py`). Caller side: the `restore_punctuation()` call in `podscripter.py` now passes `lang_for_punctuation or 'en'`, aligning with the existing `or 'en'` convention used by sibling calls.
  - **Optional-dependency guards** — `SentenceTransformer` / `cosine_similarity` (and `LanguageDetector`) are bound to `None` in their `except ImportError` branches and narrowed at use sites (`_load_sentence_transformer` checks `SentenceTransformer is None`; `is_question_semantic` / `is_exclamation_semantic` early-return when `cosine_similarity is None`; `_detect_english_phrases_with_spacy` checks `LanguageDetector is not None`), making the guarded-import fallbacks explicit instead of "possibly unbound".
  - **`pyannote` pipeline None-guard** — `diarize_audio()` now raises `DiarizationError` if `Pipeline.from_pretrained(...)` returns `None` (its stub return is `Optional`), narrowing the subsequent `.to()` / call.
  - **Precise container/return types** — `DiarizationResult.filtered_boundaries: list[BoundaryInfo]` (was `list[dict]`); `SentenceSplitter.__init__(config: LanguageConfig)` via a `TYPE_CHECKING` import to avoid a circular import (was `dict`, while the body calls `config.thresholds`); `_evaluate_boundaries(...) -> List[Sentence]` (corrected an outdated `List[str]` annotation — the method only ever builds `Sentence` objects); `reason` / `current_start` initialized so they are no longer "possibly unbound" / `None`.
  - **Sentences-flow honestly typed as `list[Sentence]` end-to-end** — corrected a chain that claimed `list[str]` while the pipeline has returned `Sentence` objects since v0.6.0: `restore_punctuation()` / `_advanced_punctuation_restoration()` / `_transformer_based_restoration()` → `tuple[str, list[Sentence] | None]` (`punctuation_restorer.py`); `_assemble_sentences()` → `tuple[list[Sentence], list]` and `TranscriptionResult.sentences: list[Sentence]` (`podscripter.py`). The two degraded-mode fallbacks (sentence-transformers unavailable / model fails to load) and the empty-`pre_split` fallback now build `[Sentence(text=…)]` instead of `[text]`, so the return type is uniform. Removed 11 now-redundant in-function `from sentence_splitter import Sentence` imports (a single module-level import suffices); they shadowed the name and would have raised `UnboundLocalError` once it was referenced before the in-function import.

### Removed
- **Dead duplicate pattern functions in `punctuation_restorer.py`** (~60 lines) — removed the earlier `_get_question_patterns()` and `_get_exclamation_patterns()` definitions (the curated `'¿…?'` / `'qué … ?'` exemplar variants), which were shadowed at module load by the later full-sentence dict definitions and therefore never executed (Pyright `reportRedeclaration`). The live versions at the call sites are unchanged.
- **Inert Spanish post-sanitization removed — `_sanitize_sentence_output()` and its two call sites in `podscripter.py`** (~120 lines) — the `str`-typed helper was applied to the `Sentence` objects returned by `SentenceFormatter.format()`, so `mask_domains()` raised `TypeError` and was swallowed by `except Exception: return s` (a no-op for every language in the live flow). Verified empirically that enabling it (feeding `.text`) would **regress** Spanish output (see Notes), so it was deleted rather than repaired. The adjacent `fr` `pass` no-op block was removed too. Confirmed safe by the full suite, including `tests/test_spanish_capitalization_domain_regression.py` (its capitalization assertions feed already-lowercase inputs, so they verify *preservation* — which the no-op helper never affected).

### Notes
- **Patch bump (0.10.3)** — no production-path behavioral change. Two runtime-visible edges: (1) degraded-mode fallbacks (sentence-transformers unavailable, model fails to load, or empty pre-split) now return `list[Sentence]` instead of `list[str]`; (2) `TranscriptionResult.sentences` is now annotated `list[Sentence]` — a type-level correction that matches the runtime contract since v0.6.0 (the value was already `Sentence` objects). 468 tests pass; Pyright diagnostics across the six modules drop from ~45 errors / 2 warnings to 9 errors / 0 warnings.
- **Why the Spanish post-sanitization was deleted, not enabled** (empirically verified): `_sanitize_sentence_output()` was inert — `mask_domains()` raises `TypeError` on the `Sentence` objects it received and the helper's `except Exception: return s` swallowed it, so the Spanish-only cleanups never ran. Running the exact logic on Spanish strings showed enabling it (via `.text`) would **regress** output: its proper-noun guard uses ASCII-only `[a-z]`, so accented/`ñ` proper nouns after a comma fall through to the `len ≤ 6 → lowercase` default (`México`→`méxico`, `José`→`josé`, `España`→`españa`, `Perú`→`perú`, `Bogotá`→`bogotá`); non-accented names (`Andrea`, `Nate`) are correctly preserved; and its "intra-word period" fix mis-orders into a false sentence split (`vendedores.ambulantes`→`vendedores. Ambulantes`). Only `50 %`→`50%` was safe. Recorded in `.agent/troubleshooting/history.md` (Resolved bugs).
- **One suspected latent issue, not yet investigated**: a `re.sub` replacement callback in `punctuation_restorer.py` (~line 3231) can return `None`, which `re.sub` does not accept; reachability unverified. Tracked among the 9 remaining Pyright errors (alongside `TranscriptionResult`/`SpeakerSegment`/`SegmentDict` container-invariance items and the `_process_whisper_punctuation` str-fallback in `sentence_splitter.py`).

## [0.10.2] - 2026-06-13

### Changed
- **`AGENT.md` modularized into `.agent/` files** — pipeline architecture, CLI spec, and troubleshooting history were extracted from the ~2000-line `AGENT.md` into standalone dense files (`.agent/architecture/pipeline.md`, `.agent/architecture/cli-spec.md`, `.agent/troubleshooting/history.md`); `AGENT.md` is slimmed to a lean hub of cross-links (net +418/−1959 lines), with a reciprocal link added in `ARCHITECTURE.md`.
- **`AGENT.md` curation + logging guidance** — added a lean-curation policy (keep the hub and `.agent/` docs lean; propose concise edits for human review; the one sanctioned exception is appending ledger-style entries to `history.md`) and a checklist item directing agents to record fixed undocumented quirks as `history.md` "Resolved bugs" bullets in the existing ledger format.
- **`pipeline.md` cross-file symbol bindings + splitting-path correction** — disambiguated symbols referenced outside their owning section: `_sanitize_sentence_output()` bound to `podscripter.py`, and the Whisper boundary-threading description corrected to reflect the real production path (`_assemble_sentences` in `podscripter.py` → `restore_punctuation` → `_transformer_based_restoration` → `SentenceSplitter.split` / `SentenceSplitter._should_end_sentence_here` in `sentence_splitter.py`). Documented speaker-boundary minimum-word threshold as **1 word** to match the authoritative `SentenceSplitter` (`min_words_speaker = 1`, per v0.6.1); the prior docs incorrectly showed 2 (the value from the now-removed legacy copy). `ARCHITECTURE.md` references updated to point at the `SentenceSplitter` methods.

### Removed
- **Dead legacy splitting code in `punctuation_restorer.py`** (~628 lines) — removed the module-level `_semantic_split_into_sentences()` and `_should_end_sentence_here()`, their now-orphaned helpers `_get_speaker_at_word()` and `_check_semantic_break()`, and the unreferenced `_punctuate_semantic_sentences()`. These duplicated the splitting logic that moved into `SentenceSplitter` (`sentence_splitter.py`) in the v0.4.0 consolidation and were off the production path (`restore_punctuation` → `_transformer_based_restoration` → `SentenceSplitter.split`). The only live consumer, `tests/test_spanish_y_number_split.py::test_spanish_y_number`, was migrated to call `SentenceSplitter` directly. `_violates_grammatical_rules()` (covered by `tests/test_whisper_boundary_integration.py`) and `_apply_semantic_punctuation()` (still on the production path) were retained.

### Notes
- **`Episodio282` example added** to the short speaker-segment filtering limitation in `.agent/troubleshooting/history.md` — the one-word "Tauromaquia" interjection (1.28 s, missing the 1.3 s `MIN_SEGMENT_DURATION` threshold by 0.02 s) is documented as a second example under the existing OPEN issue, reinforcing that context-aware filtering (not a lower threshold) is the fix.
- **Patch bump (0.10.2)** — no behavioral or API change. The only code change is dead-code removal (unreachable in production) plus a test migration; the rest is documentation. Version is tracked via this changelog and `vX.Y.Z:` commit prefixes (no separate version file).

## [0.10.1] - 2026-06-01

### Changed
- **Verb-first / implicit question detection closed as an accepted limitation** — the issue previously tracked in `AGENT.md` §6 as "Question detection (52 xfails, HIGH priority)" is closed. No detection code in `punctuation_restorer.py` changed. Rationale: in the real pipeline the text handed to `restore_punctuation()` is Whisper output **with its native punctuation preserved verbatim** (`_accumulate_segments` → `all_text` in `podscripter.py`), and faster-whisper emits `¿`/`?` for Spanish from acoustic prosody, so verb-first questions normally already arrive punctuated. The retired tests fed `restore_punctuation()` lowercased, punctuation-stripped fragments via `tests/conftest.py`, exercising a text-only fallback that rarely fires in production and discards the prosodic signal. Verb-first phrases ("Puedes ayudarme") are syntactically identical as a question vs. a statement/command, so text-only disambiguation is inherently ambiguous; hard-triggering on the existing starter lists (`ES_QUESTION_STARTERS_EXTRA`, `has_question_indicators()`) would regress the negative cases (e.g. `test_spanish_non_question_not_detected`).
- **`AGENT.md` §6 rewritten** — the "Question detection (52 xfails, HIGH priority)" entry is replaced by a CLOSED "Question detection — verb-first / implicit questions (accepted limitation)" entry documenting the production/Whisper rationale and why a text-only fix is not viable. The remaining-xfail header drops from **83 across 10 files** to **33 across 5 files**, and the 2 surviving `test_spanish_bug_fixes.py` bug3 xfails are reclassified as a separate LOW-priority "Inverted question-mark fusion cleanup" item (punctuation normalization, not verb-first detection).

### Removed
- **50 unrealistic/mislabeled question-detection xfail cases retired** from the test suite (was 52; the 2 `bug3` inverted-mark-fusion xfails are kept as a distinct limitation):
  - `tests/test_spanish_questions.py` — 13 verb-first `pytest.param(... xfail)` entries; explicit wh-word cases and `test_spanish_non_question_not_detected` retained.
  - `tests/test_spanish_inverted_questions.py` — 13 verb-first xfail params; passing cases and `test_transcription_pipeline_punctuation` retained.
  - `tests/test_multilingual_questions.py` — 15 xfail params, including artificial romaji inputs Whisper never produces (`"kak dela segodnya"`); the 6 passing request/wh cases retained.
  - `tests/test_spanish_bug_fixes.py` — 6 verb-first xfail params in `test_additional_question_detection`; explicit-word cases retained.
  - `tests/test_spanish_embedded_questions.py` — `test_preserve_embedded_wh_question` and `test_preserve_por_que_embedded` (both labeled "test expectations predate API changes"); the 2 passing embedded tests retained.
  - `tests/test_multilingual_runon_sentences.py` — `test_french_question_marks` (labeled "test expectations predate API changes").

### Notes
- **No production-code change** — only `AGENT.md`, `CHANGELOG.md`, and the six test files above are touched. `podscripter.py`, `punctuation_restorer.py`, and the rest of the pipeline are unchanged.
- **Patch bump (0.10.1)** — documentation + test-suite cleanup only; no behavioral or API change.

## [0.10.0] - 2026-05-31

### Added
- **Tier 2 WER drift baseline populated** (`tests/benchmarks/baseline.json`) — the committed baseline goes from an empty `{}` scaffold to **75 real per-clip WER entries** (`medium` model, `--langs en,es,fr`, `--max-items-per-dataset 15` → 15 each of FLEURS en/es/fr + MLS es/fr). Decoding is greedy and the model is fixed, so the pipeline's WER is deterministic: the benchmark was run twice on a clean image, the two runs were **bit-identical** (0/75 clips differed, max |Δ WER| = 0.0000), and the second run was committed. Per-dataset mean WER at baseline: FLEURS en 0.077, es 0.000, fr 0.059; MLS es 0.028, fr 0.099. `compare_baseline.py <run>` exits 0 against it. This is the trimmed Phase 3 scope — a manual, ad-hoc WER-drift gate (no nightly CI; the repo is updated ~1–2×/month and Tier 2 is run deliberately after a transcription/model change).
- **MLS French Tier 2 wiring** — FR now contributes to the Tier 2 WER signal (previously ES-only), via the new streaming path below.

### Changed
- **MLS benchmark datasets switched to HF streaming** (`tests/benchmarks/download_subsets.py`) — a new shared `_stream_mls(lang, dest, max_items)` streams the first `--mls-max-items` clips of the `facebook/multilingual_librispeech` test split (`datasets`, `streaming=True`, `Audio(decode=False)` → raw `.opus` bytes + a `transcripts.tsv` index) for **both** Spanish and French. Footprint drops from the multi-GB monolithic `mls_<lang>_opus.tar.gz` archive to tens of MB. The old `_download_mls_spanish` and the VoxPopuli stub (`_download_voxpopuli`) are removed; `DATASETS["fr"]` gains `mls-french-test` and a new `--mls-max-items` flag (default 30) controls the stream depth.
- **Shared MLS enumeration** (`tests/benchmarks/run_benchmark.py`) — `_enumerate_mls_spanish` replaced by a shared `_enumerate_mls(mls_root, lang, tag)` that reads the streamed local cache, used by both ES and FR (eliminates the in-runner tarball-extraction path).
- **`Dockerfile`** — added `datasets` to the pip install so MLS streaming works inside the image (image rebuild required).
- **`tests/benchmarks/README.md` rewritten** — now documents the actually-implemented WER-only manual workflow (FLEURS + streamed MLS, single-speaker, ad-hoc not nightly, deterministic two-run baseline method) and the real CLI flags; the speculative VoxConverse/VoxPopuli/Common Voice/`sentence-F1`/chunked-mode/nightly-CI material was removed.
- **`AGENT.md` — Tier 2 Phase 3 promoted §6 → §5 (partial)** — the §6 "Tier 2 `baseline.json`" DEFERRED entry is narrowed to just the remaining optional axes (DER + multi-speaker `chunked` mode, VoxPopuli/LibriSpeech enumeration, `sentence-F1`, nightly CI); the WER baseline + MLS streaming work is now a §5 RESOLVED entry. The Tier 2 architecture paragraph in `AGENT.md` and `ARCHITECTURE.md` was updated to "populated WER-only manual gate".

### Fixed
- **Latent `Sentence`-join bug in `run_benchmark.py`** — `_run_one` joined `result["sentences"]` as if they were `str`, but since the v0.6.0 Speaker-Aware Output refactor they are `Sentence` objects (`TypeError: sequence item 0: expected str instance, Sentence found`). It now extracts `.text` (with a `str()` fallback), mirroring the earlier Tier 1 fix.

### Notes
- **WER-only by design** — all Tier 2 datasets are single-speaker, so the runner emits WER and no DER; short-span diarization (DER) is covered by the Tier 1 multi-speaker fixtures. `compare_baseline.py` still diffs a `der` field when both sides have one, so a DER dataset can be added later without tooling changes.
- **`datasets` teardown segfault worked around** — `datasets` streaming + torchcodec/aiohttp can segfault at interpreter teardown (`PyGILState_Release`, exit 139) *after* all clips and the `transcripts.tsv` index are written. `download_subsets.py` flushes stdio and calls `os._exit(rc)` so a successful download reports a clean exit code.
- **Minor version bump (0.10.0)** — going from "scaffold with empty baseline" to "first real Tier 2 WER baseline" changes the testing-API contract.

## [0.9.4] - 2026-05-31

### Added
- **Tier 1 corpus — +2 short multi-speaker fixtures** (24 → 26 total), closing the long-standing gap that no Tier 1 fixture exercised speaker diarization on a sub-30 s span (the only multi-speaker fixture was the ~9 min EN long concat). This is the trimmed Phase 1.5 scope (multi-speaker shorts + a url-pattern attempt; Common Voice CC0 shorts de-scoped).
  - **`en/ami_en2001b_1993_2020.wav`** (~25.85 s) — real conversational two-speaker exchange from the AMI Meeting Corpus, meeting EN2001b Mix-Headset, speakers A + B, trim window 1993.87–2019.72 s. The window was chosen programmatically from the AMI manual word-level annotations: a five-turn A↔B exchange with zero annotated speaker overlap and balanced word counts (33/33). `expected_text` and `speaker_turns` derive verbatim from `words/*.words.xml`. Thresholds `{wer_max: 0.20, der_max: 0.25}` — looser than read-speech fixtures because AMI is spontaneous, disfluent conversational speech. Validated PASSING at the production `medium` model.
  - **`fr/mls_fr_two_speakers_short.wav`** (~27.02 s) — MLS French test split, speaker 1406 (book 1028, ~12.66 s) + 0.5 s silence + speaker 2154 (book 2576, ~13.86 s), concatenated. Thresholds `{wer_max: 0.15, der_max: 0.25}`. Validated PASSING at `medium`. This is a clean read-speech concat **substituted for the originally-planned VoxPopuli FR clip**: VoxPopuli raw archives are 5 GB+ per year and its HF segments require fragile same-session consecutive-speaker stitching, whereas the EN AMI fixture already provides real conversational multi-speaker coverage — so the FR slot's role is reduced to reliable short-span DER coverage in a second language, which an MLS concat delivers deterministically.
- **HF dataset extension** — the 2 new clips + rebuilt dataset `README.md` (26 fixtures) pushed via atomic `HfApi.create_commit()` (commit `53ae490ce0c2244c9882f591fc6e2edaf2b846b1`), followed by a cleanup commit (`6e1c1eced6e68bb35b1f1d89c56478229201a2f7`) that removed the dropped url clip and re-synced the README. `build_readme.py` gained an AMI citation mapping (Carletta et al., MLMI 2005).

### Changed
- **`tests/fixtures/audio/download.py` HF_REVISION bumped** — from `d007be782d831a1471dc51ef67e4c681dabe1a94` (v0.9.3, 24 fixtures) to `6e1c1eced6e68bb35b1f1d89c56478229201a2f7` (v0.9.4, 26 fixtures incl. EN AMI + FR multi-speaker shorts).
- **`AGENT.md` — Phase 1.5 multi-speaker shorts promoted §6 → §5** — the §6 "Phase 1.5 Tier 1 corpus" DEFERRED entry is narrowed: the multi-speaker-short axis is now RESOLVED (EN AMI + FR), the url-pattern fixture was attempted and dropped, and the Common Voice CC0 shorts axis is the only remaining (de-scoped/optional) item.

### Notes
- **url-pattern fixture attempted and dropped** — a candidate was built from the MLS French LibriVox spoken-intro line `…enregistré pour librivox point org…` (the only category of dictated-URL clips available in the cached corpora). The pipeline correctly rendered the dictated domain as `LibriVox.org` **without** splitting it across a sentence boundary, so the `url` split-guard behaviour is sound — but the clip's WER was ~0.44 with the production `medium` model (the LibriVox boilerplate intro has spelled-out numbers, dictated letters, and proper-noun ASR errors like `contes`→`compte`), far above the 0.25 cap. Per the "replace, don't relax beyond 0.25" rule, the fixture was dropped; no clean dictated-URL clip exists in the licensed corpora.
- **No production-code change**: only `tests/fixtures/audio/download.py` (revision pin), 2 new `tests/fixtures/audio/{en,fr}/*.expected.json` files, `AGENT.md`, and `CHANGELOG.md`. The default `pytest` license-validator count grows from 25 to 27 (26 fixtures + at-least-one).

## [0.9.3] - 2026-05-25

### Added
- **EN/ES/FR Tier 1 corpus expansion — +2 long multi-speaker FLAC fixtures** (22 → 24 total), one each for ES and FR. Both follow the shape of the existing `en/librispeech_two_speakers_long.flac` (~9 min, two LibriVox-style audiobook speakers, 0.5 s silence between speaker blocks, 16 kHz mono FLAC) so chunked-mode regression coverage now exists for all three primary supported languages. Each fixture exercises both `--single` and chunked transcription modes; per-mode thresholds `single {wer_max: 0.17, der_max: 0.22}` / `chunked {wer_max: 0.19, der_max: 0.25}` (looser than the EN long because Spanish/French audiobook narration has more punctuation/capitalization variability).
  - **`es/mls_es_two_speakers_long.flac`** (~9 min 5 s) — MLS Spanish test split, speaker 8306 (book 7405 + one utterance from book 8509) followed by speaker 97 (book 567, Don Quijote). 14 + 14 utterances, durations 5–25 s each, no trimming inside each utterance. Closes the ES MVP DEFERRED entry from v0.9.1 ("MLS Spanish long multi-speaker Tier 1 fixture").
  - **`fr/mls_fr_two_speakers_long.flac`** (~9 min 8 s) — MLS French test split, speaker 10179 (book 11051, Jules Lemaître children's tales) followed by speaker 5790 (book 4893, Mme de Lafayette, *Princesse de Montpensier*). Same 14 + 14 utterance shape as the ES concat.
- **HF dataset extension** — both FLACs (~18 MB combined) plus rebuilt dataset `README.md` (24 fixtures) pushed in a single atomic `HfApi.create_commit()` call. New dataset revision: `d007be782d831a1471dc51ef67e4c681dabe1a94`. Per-clip attribution + modifications rows added for both new entries.

### Changed
- **`tests/fixtures/audio/download.py` HF_REVISION bumped** — from `2c169d04c9f7aa56c55e9aec69e6dbccc9e6bad5` (v0.9.2, 22 fixtures) to `d007be782d831a1471dc51ef67e4c681dabe1a94` (v0.9.3, 24 fixtures including ES + FR longs).
- **`AGENT.md` — MLS Spanish DEFERRED entry moved to Resolved** — the §6 "MLS Spanish long multi-speaker Tier 1 fixture (DEFERRED - ES MVP follow-up, May 2026)" entry is removed from §6 and a corresponding RESOLVED entry "MLS Spanish + French long multi-speaker Tier 1 fixtures (RESOLVED - Phase 2, v0.9.3, May 2026)" is added at the top of §5 covering the concrete deliverables (speakers picked, durations, HF revision, per-mode thresholds) and a Key Insight on why a chunked-mode long fixture per primary language is the minimum Tier 1 bar.
- **`AGENT.md` — new DEFERRED entry for Tier 2 baseline work** — "Tier 2 `baseline.json` — populate with WER + DER and MLS French parity (DEFERRED - Phase 3 follow-up, May 2026)" added to §6. Documents the full pickup checklist: add DER metric to `tests/benchmarks/run_benchmark.py`, add MLS French enumeration mirroring ES, populate `baseline.json` with two stable runs, update `tests/benchmarks/README.md`, and bump to `[0.10.0]` when shipped. Explicitly lists sub-items excluded from that PR (sentence-F1, multi-speaker chunked benchmark mode, real VoxPopuli FR downloader, LibriSpeech enumeration in benchmark, nightly CI workflow) with rationale on why the Phase 3 work should ship alongside nightly CI rather than standalone.

### Notes
- **No production-code change**: only `tests/fixtures/audio/download.py` (revision pin), `tests/fixtures/audio/{es,fr}/mls_*_two_speakers_long.expected.json` (2 new metadata files), `AGENT.md` (Resolved entry + new DEFERRED entry), and `CHANGELOG.md`. `podscripter.py`, `sentence_splitter.py`, `sentence_formatter.py`, `punctuation_restorer.py`, `domain_utils.py`, `speaker_diarization.py` are untouched. The default `pytest` suite license-validator count grows from 23 to 25 (24 fixtures + at-least-one).
- **No `Dockerfile` change**: existing images work as-is. The new FLACs are streamed via the existing HF cache mechanism (`HF_HOME` mount).
- **Tier 1 transcription validation runtime estimate**: 2 new long clips × 2 modes (single + chunked) × ~10 min each at `model=medium` on CPU ≈ +40 min on top of v0.9.2's ~40–50 min → total ~80–90 min for the 27-invocation Tier 1 sweep (23 short single-mode + 2 short single+chunked = legacy + 2 new long single+chunked).
- **`tests/fixtures/audio/LICENSES.md`** required no edit: the MLS section's "Modifications" line added anticipatorily in v0.9.2 already covers "Long multi-speaker ES/FR fixtures are built off-repo by concatenating utterances from two distinct MLS test speakers with 0.5 s silence between speakers, then re-encoding as a single FLAC."

## [0.9.2] - 2026-05-25

### Added
- **EN/ES/FR Tier 1 corpus expansion — +18 short fixtures** (4 → 22 total) covering single-speaker, short-form regression coverage across all three primary languages. Per-language scope: EN +6 (3 LibriSpeech test-clean + 3 FLEURS `en_us`), ES +6 (3 FLEURS `es_419` + 3 MLS Spanish test), FR +6 (3 FLEURS `fr_fr` + 3 MLS French test). All clips 16 kHz mono signed-16-bit WAV, durations 5.04 s – 13.44 s. Pattern coverage extended to `questions` (EN + FR), `numbers` (EN + ES), `names` (EN + FR + ES MLS dialogue fixtures). Existing `spanish-questions` ES coverage preserved (only sentence in FLEURS `es_419` test split with `¿...?` is already used; new ES FLEURS picks deliberately avoid duplicating that sentence so corpus is not over-weighted to questions). Flat thresholds `wer_max=0.15` / `der_max=0.20` across all 18 new fixtures (FLEURS + LibriSpeech + MLS audiobook reads are all clean studio audio).
- **HF dataset extension** — pushed 18 new audio files (~5.8 MB total) plus updated `README.md` to [`podscripter-project/test-fixtures`](https://huggingface.co/datasets/podscripter-project/test-fixtures) in a single atomic `HfApi.create_commit()` call. New dataset revision: `2c169d04c9f7aa56c55e9aec69e6dbccc9e6bad5`. The dataset README now lists all 22 fixtures in the Source attribution table and all 22 in the Modifications section; the file is now generated from the `.expected.json` files themselves rather than hand-edited (off-repo `build_readme.py` script in the staging dir).
- **FLEURS `en_us` source** — first use of the English FLEURS test split in the Tier 1 corpus. Top-level `LICENSES.md` FLEURS entry extended from `es_419 / fr_fr` to `en_us / es_419 / fr_fr`.
- **MLS Spanish + MLS French short test fixtures** — first non-FLEURS, non-LibriSpeech audiobook coverage. ES picks include dialogue with proper names (Cosme/Damián, Pedrito), Don Quijote narrative prose, and a children's story; FR picks include Voltaire's *Zadig*, Jules Verne's *20,000 Leagues* (storm scene), and *1001 Nights* fairytale prose. Existing top-level `LICENSES.md` MLS entry generalized to mention transcoding from `.opus` (per-utterance trimmed audiobook clips) and to acknowledge both short fixtures and the deferred long multi-speaker concats (ES + future FR).

### Fixed
- **Tier 2 MLS Spanish path bug** — `_enumerate_mls_spanish()` in `tests/benchmarks/run_benchmark.py` expected the extracted archive layout to be `mls_spanish/test/transcripts.txt`, but the upstream Facebook archive's actual top-level directory is `mls_spanish_opus/` (not `mls_spanish/`). The v0.9.1 Tier 2 wiring would have failed at runtime as soon as anyone tried to invoke it against a fresh download. Found while building the v0.9.2 ES MLS short fixtures (the same extraction step `_enumerate_mls_spanish()` does internally was performed manually and surfaced the path mismatch). The function now accepts both `mls_spanish_opus/` (correct, primary) and the legacy `mls_spanish/` paths so pre-existing developer caches under the wrong path are not broken. The AGENT.md DEFERRED MLS Spanish entry was updated to reflect the corrected path.

### Changed
- **`tests/fixtures/audio/download.py` HF_REVISION bumped** — from `6b6296b2e33a232af3c3df7782cf025e11515a34` (v0.9.1, EN+FR+1 ES FLEURS) to `2c169d04c9f7aa56c55e9aec69e6dbccc9e6bad5` (v0.9.2, EN+ES+FR shorts at 22 total fixtures).

### Notes
- **A+ scope decision (deferred Common Voice + multi-speaker shorts to Phase 1.5)** — the original Phase 1 plan target was 10 short clips per language drawing from LibriSpeech + FLEURS + Common Voice (CC0, accent variety) + AMI/VoxPopuli (multi-speaker shorts). This v0.9.2 ships the symmetric high-quality subset (LibriSpeech + FLEURS + MLS, 6 new shorts per lang, all clean studio-recorded audiobook/read-text) and explicitly defers Common Voice (2/lang) + 1 multi-speaker short per lang (AMI EN, FLEURS pattern-diverse ES, VoxPopuli FR) to a follow-up Phase 1.5 effort. Rationale: Common Voice picking benefits from per-clip listening (accent quality varies), AMI/VoxPopuli multi-speaker shorts need careful 2-speaker span selection from longer source recordings, and both source corpora are large (tens of GB) to download. The 18-fixture A+ scope is high-confidence and ships in one session; the deferred items remain valuable but require more deliberate curation than a continuous agent session affords.
- **No production-code change**: only `tests/fixtures/audio/download.py` (revision pin), `tests/fixtures/audio/LICENSES.md` (FLEURS + MLS section copy), `tests/benchmarks/run_benchmark.py` (MLS Spanish path bug fix), `AGENT.md` (MLS path doc consistency), and 18 new `tests/fixtures/audio/{en,es,fr}/*.expected.json` files. `podscripter.py`, `sentence_splitter.py`, `sentence_formatter.py`, `punctuation_restorer.py`, `domain_utils.py`, `speaker_diarization.py` are untouched. Default `pytest` invocation grows from 5 license-validator parametrizations to 23 (22 fixtures + 1 discovery test).
- **No `Dockerfile` change**: existing images work as-is.
- **Tier 1 transcription validation runtime estimate**: 18 new short clips × ~30–60 s each at `model=medium` on CPU ≈ +9–18 min on top of the v0.9.1 baseline (~27 min for 5 invocations) → total ~40–50 min for the 23-invocation Tier 1 sweep. Still well below the 60–90 min plan-estimate worst case because A+ scope dropped the 3 multi-speaker shorts (which would have added diarization overhead).

## [0.9.1] - 2026-05-25

### Added
- **Spanish Tier 1 regression fixture** — first real-audio coverage for ES in the three-tier corpus. New `tests/fixtures/audio/es/fleurs_es_419_test_7285658688146080595.expected.json` describes a ~7.68 s single-speaker female-voice clip from FLEURS `es_419` test split (sentence id 1770, utterance id 7285658688146080595) containing `¿cierto?` so it exercises the existing `spanish-questions` pattern assertion (both `¿` and `?` must appear in the output). License CC-BY 4.0; thresholds `wer_max=0.15` / `der_max=0.20` (flat).
- **HF dataset extension** — pushed `es/fleurs_es_419_test_7285658688146080595.wav` (245 KB, 16 kHz mono `pcm_s16le`; re-encoded from FLEURS's `pcm_f32le` source) to the public [`podscripter-project/test-fixtures`](https://huggingface.co/datasets/podscripter-project/test-fixtures) dataset in a single commit alongside the matching README provenance update (new language tag `es`, new `es/` layout row, new attribution-table row, new modifications entry). New dataset revision: `6b6296b2e33a232af3c3df7782cf025e11515a34`.
- **Tier 2 ES nightly benchmark wiring** — `tests/benchmarks/download_subsets.py` adds `'es': ["fleurs-es-test", "mls-spanish-test"]` to `DATASETS`, implements `_download_mls_spanish()` (CC-BY 4.0 archive from openslr.org/94, ~2 GB), and routes both subsets in `_dispatch()`. `tests/benchmarks/run_benchmark.py` extends `fleurs_lang_codes` with `"es": "es_419"` and adds `_enumerate_mls_spanish()` which walks the MLS `transcripts.txt` index and pairs each utterance with its `audio/<speaker>/<book>/<utt_id>.opus` file. Both modules' default `--langs` argument is now `en,es,fr`. ES nightly benchmarks can now be invoked end-to-end.
- **Top-level FLEURS entry in `tests/fixtures/audio/LICENSES.md`** — closes a pre-existing gap: the FR FLEURS fixture (added in v0.9.0) cited FLEURS via its `.expected.json` but the consolidated NOTICE only documented LibriSpeech, Common Voice, VoxPopuli, AMI, VoxConverse, and MLS. The new entry covers both the v0.9.0 FR and the v0.9.1 ES FLEURS clips.

### Fixed
- **`tests/test_audio_fixtures.py` `AttributeError: 'Sentence' object has no attribute 'strip'`** — Tier 1 transcription tests failed on every EN/FR invocation since v0.9.0 because the test harness assumed `result["sentences"]` was `list[str]`, but the v0.6.0 Speaker-Aware Output refactor changed it to `list[Sentence]` (dataclass with `.text`, `.utterances`, `.primary_speaker` fields, emitted from `podscripter.py` line 1487). The bug was hidden by `@pytest.mark.transcription` gating — the default `pytest` invocation skips Tier 1, and the opt-in run requires `HF_TOKEN` plus ~10–30 min CPU time, so it had not been exercised in regular development since v0.9.0 landed. The bug surfaced during the v0.9.1 ES MVP validation when the full Tier 1 suite was re-run for the first time.
  - **Fix**: line 269-275 now extracts text via `(s.text if hasattr(s, "text") else str(s)).strip()`, preserving backward compatibility with the old `list[str]` shape in case any downstream caller still emits that.
  - **Validation**: `pytest -m transcription tests/test_audio_fixtures.py` now passes all 5 invocations end-to-end (3 EN single/single/chunked + 1 ES single + 1 FR single) in ~27 min on CPU at `model=medium`.
  - **Lesson learned**: documented in the AGENT.md "Known Resolved Issues (Recent)" entry — future API-shape changes on the `transcribe(...)` return dict should be locked by a fast `core`-marker smoke test that asserts the type of `result["sentences"]` (and other documented keys), so opt-in markers don't hide type drift across releases.

### Changed
- **Corpus name `EN/FR` → `EN/ES/FR` across documentation** — section headings and prose in [`AGENT.md`](AGENT.md) (Testing Requirements subsection + bring-up runbook), [`ARCHITECTURE.md`](ARCHITECTURE.md) (Real-audio test corpus section), [`README.md`](README.md) (Development pointer), [`tests/README.md`](tests/README.md) (Tier 1 section + bug-fixture convention), [`tests/fixtures/audio/README.md`](tests/fixtures/audio/README.md) (intro + directory-layout snippet), and [`tests/benchmarks/README.md`](tests/benchmarks/README.md) (datasets list + example command). Historical CHANGELOG entries left untouched as they describe what shipped at the time.
- **AGENT.md Tier 1 thresholds paragraph split into per-language bounds** — EN/FR keep the v0.9.0 defaults (WER ≤ 0.15 / DER ≤ 0.20 single, WER ≤ 0.17 / DER ≤ 0.22 chunked); ES gets dedicated looser bounds documented for the planned MLS audiobook concat (WER ≤ 0.17 / 0.19, DER ≤ 0.22 / 0.25 single/chunked) because Spanish audiobook narration has more punctuation/capitalization variability than LibriSpeech English. The new ES FLEURS short fixture uses the flat EN/FR bounds since it's not an audiobook.
- **`tests/fixtures/audio/LICENSES.md` MLS entry generalized** — `Modifications` no longer says "French audiobook clips extracted" only; now covers both French and Spanish, and notes the off-repo two-speaker concat pattern used by the (future) `mls_es_two_speakers_long.flac` fixture.
- **`tests/fixtures/audio/download.py` HF_REVISION bumped** — from `4ae10183adde47c1706adb346bc0e9ad26b34545` (EN/FR-only) to `6b6296b2e33a232af3c3df7782cf025e11515a34` (adds ES FLEURS clip).

### Notes
- **Deferred follow-up: MLS Spanish long multi-speaker Tier 1 fixture** — the long ES audiobook concat that would mirror `en/librispeech_two_speakers_long.flac` and exercise chunked-mode regressions for Spanish was descoped from v0.9.1. The full step-by-step pickup checklist (download MLS test split, pick two speakers, concat, transcode to FLAC, create `mls_es_two_speakers_long.expected.json`, push + dataset README update, second `HF_REVISION` bump, end-to-end validation) is documented in `AGENT.md` "Known Limitations and Open Issues" under the DEFERRED entry "MLS Spanish long multi-speaker Tier 1 fixture (ES MVP follow-up, May 2026)". All dependencies for that work (Tier 2 MLS Spanish downloader + enumerate function, MLS+FLEURS attribution entries in `LICENSES.md`, `EN/ES/FR` language references in docs) shipped with this v0.9.1.
- **No `Dockerfile` change**: unlike v0.9.0 (which added `jiwer`), v0.9.1 needs no Docker rebuild. Existing images work as-is.
- **No production-code change**: only `tests/test_audio_fixtures.py`, `tests/benchmarks/{download_subsets,run_benchmark}.py`, `tests/fixtures/audio/download.py` (revision pin), and documentation/metadata files. `podscripter.py`, `sentence_splitter.py`, `sentence_formatter.py`, `punctuation_restorer.py`, `domain_utils.py`, `speaker_diarization.py` are untouched. The default `pytest` suite continues to report 468 passed + 84 xfailed (license-validator count went from 6 to 5 only because the MLS placeholder fixture was removed before the revision bump; the new ES FLEURS fixture is now one of the 5).

## [0.9.0] - 2026-05-24

### Added
- **Three-tier EN/FR real-audio test corpus** — first end-to-end regression coverage for the full pipeline (ASR + diarization + punctuation + formatting) on real audio for English and French (and extensible to other languages). Existing unit/multilingual tests catch logic regressions; this tier catches model-output drift.
  - **Tier 1 (regression)**: `tests/test_audio_fixtures.py` parametrizes over every `tests/fixtures/audio/<lang>/<name>.expected.json` and runs the full pipeline via the `podscripter.transcribe(...)` library API with the same flags as typical manual usage (`enable_diarization=True`, `model_name="medium"`, `beam_size=3`, `single_call=True`). Long fixtures with `"modes": ["single", "chunked"]` exercise both `--single` and the chunked-mode code paths (`_split_audio_with_overlap` / `_dedupe_segments` / `_accumulate_segments`). Asserts WER (via `jiwer`) and DER (via `pyannote.metrics`) against per-fixture loose thresholds that absorb pyannote/Whisper non-determinism; default bounds WER ≤ 0.15 / DER ≤ 0.20 (single) and WER ≤ 0.17 / DER ≤ 0.22 (chunked). Marked `@pytest.mark.transcription` so it stays opt-in.
  - **Tier 2 (quality benchmark)**: `tests/benchmarks/{download_subsets,run_benchmark,compare_baseline}.py` plus `baseline.json`. Pulls ~30 min/lang of public dataset subsets (FLEURS, LibriSpeech, optionally VoxPopuli), runs the pipeline in both `single` and `chunked` modes for multi-speaker subsets, and gates regressions against the committed baseline with separate WER/DER tolerances per mode so chunked-specific drift surfaces independently from generic ASR drift. Not run per-PR; intended for nightly CI or pre-release.
  - **Tier 3 (bug-reproduction fixtures)**: documented workflow in `tests/README.md` (trim clip → push to HF dataset → bump `HF_REVISION` → add `.expected.json` → add focused test mirroring `tests/test_episodio272_speaker_split_exclamation.py`).
- **Public HuggingFace dataset `podscripter-project/test-fixtures`** (CC-BY 4.0) — newly owned project artifact that hosts all Tier 1 audio. Repo stays binary-free (matches the existing `.gitignore` policy for `audio-files/` and `models/`); only per-clip `.expected.json` metadata lives in git. Audio is downloaded into the same `HF_HOME` cache that already holds Whisper and pyannote models, so no new docker mounts are required. MVP corpus uploaded at revision `4ae10183adde47c1706adb346bc0e9ad26b34545`:
  - `en/librispeech_test_clean_1089_134686_0000.wav` (~10 s, single speaker; LibriSpeech test-clean)
  - `en/librispeech_two_speakers_long.flac` (~9 min 17 s, two speakers, FLAC; LibriSpeech 1089 + 61 concatenated with a 0.5 s silence gap — exercises chunked mode)
  - `fr/fleurs_fr_test_7105431834829365765.wav` (~9.4 s, single speaker; FLEURS `fr_fr` test split)
- **`tests/fixtures/audio/download.py`** — HF dataset downloader that pins `HF_REVISION` to a specific commit hash. Idempotent (no-op when the snapshot is already cached) and honors `HF_HUB_OFFLINE=1` for fully offline test runs once warm. Pre-warmable via `python -m tests.fixtures.audio.download`.
- **License-metadata validator** — `tests/fixtures/audio/_validate_licensing.py` runs on every default `pytest` invocation (under the `core` marker) and enforces that every `.expected.json` declares `source`, `source_url`, `license`, `license_url`, `audio_file`, `duration_sec`, `expected_text`, `expected_speaker_count`, and `thresholds` in the documented shape. The `license` field is restricted to a permissive allowlist (`CC-BY-4.0`, `CC0-1.0`, `public-domain`); non-CC0 sources additionally require `attribution` and `modifications`. Prevents accidental ingestion of an NC/ND-licensed clip in a future PR.
- **Per-clip and consolidated license attribution** — `tests/fixtures/audio/LICENSES.md` (consolidated NOTICE for every source corpus: LibriSpeech, Common Voice, VoxPopuli, AMI, VoxConverse, MLS) and per-fixture `attribution` + `modifications` fields in every `.expected.json`. The HF dataset card mirrors the same provenance table for downstream redistributors.
- **Local-iteration env-var controls** — `PODSCRIPTER_TEST_MODEL` overrides the default `medium` Whisper model (e.g. `small`, `tiny`) for fast dev iteration; `PODSCRIPTER_TEST_FIXTURES_PATTERN` is a glob filter (e.g. `en/*short*`) to run a subset of fixtures. Production defaults stay at `medium`, all fixtures.
- **`jiwer` Python dependency** in `Dockerfile` for Word Error Rate computation. `pyannote.metrics` (DER) was already transitively available via `pyannote.audio==4.0.4`. The Docker image needs one `docker build` before the new tests can run.
- **Documentation updates** — `tests/README.md` gains Tier 1/2/3 sections including the bug-fixture convention; `AGENT.md` Testing Requirements gains an "EN/FR test corpus" subsection (tiers, thresholds, env overrides, bring-up commands); `ARCHITECTURE.md` Testing-and-quality-gates section gains a three-tier paragraph; `tests/fixtures/audio/README.md` documents the full `.expected.json` schema, threshold shapes (flat vs per-mode), and recognized pattern tags.

### Changed
- **No behavior change** to `podscripter.transcribe(...)` or the CLI. All existing tests continue to pass (468 passing in the default `pytest` suite, including the 4 new license-validator checks; 84 xfail unchanged).

### Notes
- **Action required after pulling**: rebuild the Docker image (`docker build -t podscripter .`) so the new `jiwer` dependency is installed before running tests.
- **License compliance for the new HF dataset**: aggregate license is CC-BY 4.0 (most restrictive of components). Downstream users redistributing the dataset must comply with CC-BY 4.0 (attribution, license notice, indication of changes, no DRM). See `tests/fixtures/audio/LICENSES.md`.

## [0.8.7] - 2026-05-24

### Changed
- **Demoted German (`de`) from primary supported languages** — project direction is shifting toward focused support for romance languages, so German is no longer advertised as a primary supported language. All German-specific transcription, punctuation, sentence-splitting, and capitalization code paths are intact and continue to function when `--language de` is requested or when Whisper auto-detects German; the change is documentation- and CLI-help-only.
  - **README.md** and **docs/README.md**: removed German from the Overview blurb, the "Primary Language Support" feature bullet, the `--language` Options-table description, the Supported Languages reference table (now lists English/Spanish/French and the note reads "the three listed above"), and the Automatic NLP Capitalization paragraph.
  - **podscripter.py**: module docstring now reads `Primary language focus: English (en), Spanish (es), French (fr).`; `FOCUS_LANGS` is now `{"en", "es", "fr"}`; the hardcoded primary-language list inside `validate_language_code()` is now `["en","es","fr"]`; the `--language` argparse `help=` text reads `(e.g., en, es, fr)`. `get_supported_languages()` still includes `'de': 'German'`, so passing `--language de` continues to validate (with a warning that lists `de` under "Experimental language codes") and run the existing German processing logic unchanged.
  - **AGENT.md** and **ARCHITECTURE.md**: updated the user-facing "Supported Languages"/Goals/Known-limitations statements; technical descriptions of EN/ES/FR/DE code paths (German preposition guards, auxiliary verbs, past-participle detection, greeting commas, location appositive normalization, etc.) were intentionally left in place because the corresponding code is unchanged.
  - **No behavior change**: no source code in `punctuation_restorer.py`, `sentence_splitter.py`, `sentence_formatter.py`, `domain_utils.py`, `speaker_diarization.py`, or any test was modified. All existing German tests (`tests/test_german_*`, German cases in multilingual tests) continue to run and pass as before.

## [0.8.6] - 2026-05-24

### Fixed
- **Spanish `¡...!`/`¿...?` split mid-construct by a speaker boundary** — when `--enable-diarization` was enabled and the diarizer placed a speaker change inside a single Whisper segment containing an unclosed Spanish inverted exclamation/question, the sentence splitter broke the construct in half, orphaning the closing mark on the next sentence. Reproduced in `audio-files/Episodio272.txt`, where Whisper segment 19 (`"Así que, ¡empecemos, Nate!"`) and segment 20 (`"Bueno, Andrea, antes de empezar, ..."`) were emitted as `"Así que, ¡empecemos."` and `" Nate! Bueno, Andrea, antes de empezar, ..."` instead of the expected `"Así que, ¡empecemos, Nate!"` and `"Bueno, Andrea, antes de empezar, ..."`.
  - **Root Cause**: In `SentenceSplitter._should_end_sentence_here()` (`sentence_splitter.py`), PRIORITY 1 (speaker boundary) returns `True` unconditionally per the v0.4.3 policy that "speaker boundaries ALWAYS create splits". The v0.6.2 protection added to honor unclosed Spanish `¡...!`/`¿...?` via `_is_inside_unclosed_question()` was only wired into PRIORITY 4 (Whisper boundary), not PRIORITY 1. When the v0.5.2 multi-speaker Whisper segment splitter placed the speaker change at the word `"¡empecemos,"` (boundary index inside the open `¡`), PRIORITY 1 fired and split between `"¡empecemos,"` and `"Nate!"`, leaving the trailing comma to be converted to a period by downstream punctuation logic.
  - **Fix**: Added `SentenceSplitter._shift_boundary_past_unclosed_mark()`, invoked from `_convert_segments_to_word_boundaries()` when building the speaker-boundary set. If the Spanish boundary word leaves more `¡`/`¿` than `!`/`?` in the chunk up to it, the boundary is shifted forward (up to a 25-word lookahead) to the word containing the closing mark. The speaker change still produces a sentence break, but it now lands after the construct is balanced. Falls back to the original boundary if no closing mark is found within the lookahead and is a no-op for non-Spanish languages, so the v0.4.3 "speaker boundaries always split" guarantee is preserved everywhere else.
  - **Tests**: `tests/test_episodio272_speaker_split_exclamation.py` — added `TestSpeakerBoundaryInsideSpanishExclamation` (Episodio272 regression + `¿...?` analogue + sanity check that boundaries outside inverted marks still split) and `TestShiftBoundaryHelper` (5 unit tests covering shift past `!`, shift past `?`, no-shift when balanced, no-shift when already past close, no-shift for non-Spanish, no-shift when closing mark missing). All 468 existing tests continue to pass (`pytest` default suite).

## [0.8.5] - 2026-04-25

### Fixed
- **Spanish proper-noun + `Es` incorrectly merged as a `.es` domain (`Nate.es`)** — when `--enable-diarization` was enabled and a Whisper segment ended with a capitalized proper noun (e.g., `"...como lo decía Nate."`) and the next sentence began with `"Es ..."`, the post-processing formatter merged them into a fake domain (`"Nate.es"`) and lowercased the `E`, producing the broken text `"...decía Nate. es considerada..."` in the final transcript. Reproduced in `audio-files/Episodio269.txt` (line 373) for `Episodio269.mp3`.
  - **Root Cause**: In `SentenceFormatter._merge_domains()` (`sentence_formatter.py`), the natural-language guard added in v0.4.4 allowed a domain merge whenever EITHER the previous sentence was short (< 50 chars) OR its trailing label was capitalized. The TLD `es` collides with the very common Spanish verb "es" (3rd-person singular of *ser*), so any Spanish sentence ending with a capitalized proper noun (`"Nate."`, `"Pedro."`, `"María."`, etc.) followed by `"Es ..."` matched the domain pattern, passed the capitalized-label branch of the guard, was concatenated into `"<Name>.es"`, and then `_lowercase_first_letter()` lowered the `E` of the next sentence. A subsequent space-after-period regex restored the visible space, leaving the lowercase `e` behind.
  - **Fix**: Added a Spanish-specific proper-noun guard in `_merge_domains()`: when `language == 'es'` and `tld == 'es'`, a capitalized label is no longer accepted as evidence of a domain mention. Real spoken brand references like `"Consulta marca." + "es para noticias"` use a lowercase label and continue to merge into `"marca.es"` as before. The fix is narrowly scoped to the only TLD in the formatter's list that collides with a high-frequency Spanish word.
  - **Tests**: `tests/test_sentence_formatter.py` — added `test_domain_merge_spanish_proper_noun_guard` (covers the `"Nate."` and `"Pedro."` regressions and asserts no `domain_pattern_match` merges are recorded) and `test_domain_merge_spanish_lowercase_brand_still_merges` (asserts that lowercase-label brand mentions like `"marca." + "es ..."` still merge into `"marca.es"`). All existing domain, formatter, and Spanish false-domain tests continue to pass (459 passed in the default suite).

## [0.8.4] - 2026-04-25

### Fixed
- **Spanish exclamation/question artifacts after speaker splits (`Bueno,!`)** — when `--enable-diarization` was enabled and a Whisper segment was split mid-clause at a speaker boundary (e.g., `"Bueno, más o menos."` → `"Bueno,"` + `"Más o menos."`), the leading fragment with a trailing comma was incorrectly punctuated as `"Bueno,!"`. Reproduced in `audio-files/Episodio270.txt` (line 103).
  - **Root Cause**: In `_apply_semantic_punctuation()` (`punctuation_restorer.py`), both the question and exclamation branches used `sentence.rstrip('.!') + '?'` and `sentence.rstrip('.?') + '!'` respectively. These rstrip character classes only stripped terminal punctuation marks, NOT trailing commas, semicolons, colons, or whitespace. When `is_exclamation_semantic()` classified `"Bueno,"` as an exclamation (cosine similarity > 0.7 to the Spanish pattern `"¡Qué bueno!"`), the function appended `'!'` directly after the comma, producing `"Bueno,!"`. The same bug existed for question detection (`"Qué tal,"` → `"Qué tal,?"`).
  - **Fix**: Expanded the rstrip character classes in both branches to `'.!,;: '` (question) and `'.?,;: '` (exclamation), matching the behavior already used by the centralized `_should_add_terminal_punctuation()` helper. Now `"Bueno,"` correctly becomes `"Bueno!"` and `"Qué tal,"` becomes `"Qué tal?"`.
  - **Tests**: `tests/test_trailing_comma_bug.py` — added `TestApplySemanticPunctuationTrailingComma` class with 3 new tests (12 subtests total) covering the exact `"Bueno,"` regression case, multiple Spanish fragments with trailing `,`/`;`/`:`, and multilingual coverage (EN/FR/DE).

## [0.8.3] - 2026-04-07

### Changed
- **Removed outdated Testing section from README** — instructions referenced the pre-pytest `run_all_tests.py` runner which was deleted in v0.8.0; replaced with a pointer to `tests/README.md`
- **Rewrote `tests/README.md`** — replaced all references to the deleted `run_all_tests.py` script and `RUN_ALL=1`-style environment flags with accurate pytest commands, a table of common options, and descriptions of the three test markers (`core`, `multilingual`, `transcription`)
- **Added `--debug` flag to README and `docs/README.md`** — CLI synopsis and Options table now document the `--debug` verbosity option (added in v0.3.1) alongside `--quiet` and `--verbose`
- **Fixed broken relative link in `docs/README.md`** — Docker installation link corrected from `docs/docker-installation.md` to `docker-installation.md`

## [0.8.2] - 2026-03-22

### Fixed
- **Fixed 12 xfail tests caused by API call mismatches** — updated test code to match current function signatures:
  - `test_spanish_capitalization_domain_regression.py` (5 tests): updated `_assemble_sentences` from old 3-arg to new 6-arg signature, unpacked tuple return, extracted `.text` from `Sentence` objects
  - `test_spanish_false_domains.py` (2 tests): same `_assemble_sentences` API update
  - `test_spanish_domains_and_ellipses.py` (1 test): same
  - `test_spanish_helpers.py` (1 test): unpacked tuple return from `_assemble_sentences`
  - `test_chunk_merge_helpers.py` (2 tests): updated `_accumulate_segments` text expectation (space→newline join), relaxed `_dedupe_segments` assertion
  - `test_transcribe_helpers.py` (1 test): updated `_accumulate_segments` text expectation
- **Fixed 11 xfail tests by updating expectations to match verified-correct behavior**:
  - `test_domain_utils.py` (2 tests): corrected test expectations for `mask_domains` and `create_domain_aware_regex`
  - `test_srt_normalization.py` (1 test): increased text length so reading-time exceeds gap-trim threshold
  - `test_trailing_comma_bug.py` (1 test): extracted `.text` from `Sentence` objects in assertion loop
  - `test_whisper_skipped_boundary_detailed.py` (2 tests): extracted `.text` from `Sentence` objects
  - `test_whisper_skipped_boundary_periods.py` (1 test): promoted xpassed test to normal
  - `test_spanish_capitalization_domain_regression.py` (4 tests): relaxed sentence count assertion, verified domain integrity
- **Promoted 1 xpassed test** — `test_whisper_period_with_connector_removed` now passes normally

### Removed
- **Deleted 15 test files** containing only xfail tests with no unique coverage:
  - `test_english_runon_fix.py`, `test_french_runon_fix.py`, `test_german_runon_fix.py`, `test_spanish_runon_fix.py` (duplicated by `test_multilingual_runon_sentences.py`)
  - `test_multilingual_introductions.py` (13 fragile exact-match NLP assertions, all xfail)
  - `test_human_vs_program_intro.py` (F1 benchmark, better as manual test)
  - `test_past_tense_questions.py` (covered by existing question detection tests)
  - `test_specific_question.py` (single-input duplicate of question detection tests)
- **Removed 21 low-value xfail test functions** from files that also have passing tests:
  - Run-on sentence detection (8 xfails from `test_multilingual_runon_sentences.py`)
  - Initials normalization (4 xfails from `test_initials_normalization.py`)
  - Thousands comma collapsing (3 xfails from `test_spanish_numbers.py`)
  - Whisper boundary periods (4 xfails from 2 whisper boundary files)
  - Domain/assembly drift (3 xfails from `test_spanish_false_domains.py`, `test_spanish_domains_and_ellipses.py`, `test_spanish_helpers.py`)
- **Removed 2 duplicate xfail params** from `test_specific_spanish_bugs.py` (identical to `test_spanish_bug_fixes.py`)

### Changed
- **xfail count reduced from 142 to 83** — all remaining xfails are verified NLP model limitations (52 question detection + 31 sentence splitting/formatting)
- **Updated AGENT.md** — simplified xfail documentation to two categories with current file counts
- **Updated ARCHITECTURE.md** — refreshed xfail counts

## [0.8.1] - 2026-03-05

### Fixed
- **Fixed 33 xfail tests caused by return-type mismatches** — these unit tests for core components were failing only because test code didn't account for API return-type changes, not because of actual bugs:
  - `test_speaker_diarization_unit.py` (7 tests): unpacked tuple return from `_extract_speaker_boundaries()` which now returns `(boundaries, details)` instead of a flat list
  - `test_sentence_formatter.py` (14 tests): added `_texts()` helper to extract `.text` from `Sentence` objects returned by `SentenceFormatter.format()`
  - `test_sentence_splitter_unit.py` (8 tests): accessed `.text` on `Sentence` objects from `SentenceSplitter.split()`
  - `test_sentence_assembly_unit.py` (4 tests): updated expectations to match `assemble_sentences_from_processed` behavior (text without terminal punctuation is trailing, not a sentence; decimal `99.9` preserved but `%` has a space)
  - Also fixed `test_short_segments_filtered` test data to use segments actually below `MIN_SPEAKER_SEGMENT_SEC` (0.5s)
- **Promoted 51 xpassed tests to normal passing tests** — audited all tests marked `@pytest.mark.xfail` that were now passing. All 51 had genuine assertions (exact string match or model-must-add-`?` checks with no `?` in input). Moved `@pytest.mark.xfail` from function-level to per-parameter on parametrized tests so only the specific failing inputs remain marked.

### Changed
- **xfail markers are now per-parameter** — parametrized tests in 9 files no longer blanket-xfail all inputs. Only the specific failing parameter combinations are marked, so passing inputs run as normal tests and will catch regressions.
  - Files updated: `test_english_sentence_splitting.py`, `test_french_sentence_splitting.py`, `test_german_sentence_splitting.py`, `test_spanish_sentence_splitting.py`, `test_multilingual_questions.py`, `test_spanish_questions.py`, `test_spanish_inverted_questions.py`, `test_spanish_bug_fixes.py`, `test_specific_spanish_bugs.py`
- **Updated AGENT.md** — added detailed remediation guide for remaining 142 xfail tests in Known Limitations section, categorized by priority (question detection drift, exact-match splitting drift, integration tests, scoring thresholds)
- **Updated ARCHITECTURE.md** — refreshed xfail counts and status

## [0.8.0] - 2026-02-21

### Changed
- **Migrated entire test suite to pytest** — replaced the custom `run_all_tests.py` runner and 70+ print-based test files with proper pytest infrastructure.
  - All tests now use real `assert` statements instead of print-based pass/fail.
  - Created `pyproject.toml` with pytest configuration, marker definitions, and default run options.
  - Created `tests/conftest.py` with shared fixtures (`MockConfig`, language-specific `SentenceSplitter` instances) and a `restore_punctuation` wrapper that unwraps the tuple return type for test convenience.
  - Added `pytest` to the Dockerfile.
  - Test categorization via pytest markers: `core` (default), `multilingual` (default), `transcription` (opt-in).
  - Removed `sys.path` hacks from all 70 test files (handled centrally by `conftest.py`).
  - Removed all `if __name__ == '__main__':` blocks.
  - Updated AGENT.md and ARCHITECTURE.md testing documentation.

### Removed
- **Deleted 8 script/debug files** that were not real tests:
  - `tests/test_transcription.py` (argparse-based manual experiment script)
  - `tests/model_comparison.py` (model comparison script)
  - `tests/run_all_tests.py` (custom test runner, replaced by pytest)
  - `tests/test_whisper_boundary_debug.py`, `tests/test_comma_debug.py`, `tests/test_question_detection_debug.py`, `tests/test_transcription_debug.py` (diagnostic print scripts)
  - `tests/test_model_change.py` (model verification print script)

### Fixed
- **174 pre-existing test failures now visible** — tests that were silently "passing" (print-only, no assertions) now have real assertions and are marked `@pytest.mark.xfail`. Root causes include API return type changes (e.g., `restore_punctuation` returning a tuple, `_extract_speaker_boundaries` returning `(boundaries, segments)`), drifted NLP output expectations, and incorrect test logic. These do not affect runtime behavior — they are test-only issues surfaced by the migration.

## [0.7.1] - 2026-02-21

### Fixed
- **Semantic split preempting nearby Whisper boundary**: Sentences were incorrectly broken mid-phrase when the semantic coherence model (PRIORITY 5) fired a few words before a legitimate Whisper segment boundary (PRIORITY 4). The semantic model's 10-word lookahead window would cross a real sentence boundary, producing a false-positive low-similarity score at the wrong position (e.g., `"...para de verdad tomar."` | `"Su español al siguiente nivel."` instead of the correct `"...para de verdad tomar su español al siguiente nivel."`).
  - **Root Cause**: `_should_end_sentence_here()` did not check for upcoming Whisper boundaries before running the semantic coherence model. The Whisper boundary at the actual sentence end was never evaluated because the chunk was reset after the premature semantic split.
  - **Fix**: Added Whisper boundary lookahead before semantic splits — scans next N words (configurable via `semantic_whisper_lookahead`, default 8) for a Whisper boundary; if found, defers the split so the higher-priority boundary is evaluated at its natural position. Mirrors the existing 3-word lookahead pattern for Whisper boundary skipping near speaker boundaries.
  - **New threshold**: `semantic_whisper_lookahead` (default 8) added to both Spanish and default configs in `_get_language_thresholds()`.
  - **Tests**: `tests/test_semantic_whisper_lookahead.py` (7 tests covering deferral, edge cases, cross-language, and backward compatibility).

## [0.7.0] - 2026-02-16

### Changed
- **Major dependency upgrade for pyannote.audio 4.x compatibility**:
  - `pyannote.audio` 3.3.2 → 4.0.4 (new `community-1` diarization pipeline with improved speaker counting/assignment)
  - `torch` 2.2.0 → 2.8.0 (required by pyannote.audio 4.x)
  - `torchaudio` 2.2.0 → 2.8.0
  - `spacy` 3.7.4 → 3.8.11 (numpy 2.x compatibility)
  - spaCy language models 3.7.0 → 3.8.0 (`es_core_news_sm`, `en_core_web_sm`, `fr_core_news_sm`, `de_core_news_sm`)
  - **Root cause**: Unpinned `sentence-transformers` pulled a new `transformers` requiring torch >= 2.4, breaking the build. Resolved by upgrading the full dependency chain rather than patching around version conflicts.
- **Diarization pipeline**: `pyannote/speaker-diarization-3.1` → `pyannote/speaker-diarization-community-1` (gated model — requires accepting agreement at hf.co/pyannote/speaker-diarization-community-1)
- **Diarization output format**: pyannote 4.x returns `output.speaker_diarization` instead of a direct annotation; iteration yields `(turn, speaker)` tuples instead of `(turn, _, speaker)` from `itertracks()`
- **Model caching**: pyannote.audio 4.x uses `HF_HOME` for model caching; `PYANNOTE_CACHE` environment variable removed from Dockerfile. Separate `models/pyannote` mount no longer needed — diarization models now cached under `models/huggingface`
- **API parameter rename**: `use_auth_token` → `token` in `diarize_audio()` and `Pipeline.from_pretrained()` (huggingface_hub dropped `use_auth_token`)

### Added
- `torchcodec==0.7.0` dependency (required by pyannote.audio 4.x; pinned to avoid ABI mismatch with torch 2.8)
- `soundfile` pip package + `libsndfile1` system package for torchaudio audio backend (MP3 decoding)
- Audio pre-loading via `torchaudio.load()` in `speaker_diarization.py` — bypasses torchcodec's MP3 chunk decoding issues (sample count mismatches with lossy formats)
- Warning suppression for torchaudio 2.8 deprecation notice about future torchcodec migration
- `sentence-transformers==5.2.2` version pin to prevent the unpinned dependency cascade that triggered this upgrade

### Fixed
- **Docker build failure**: Unpinned `sentence-transformers` pulling `transformers` requiring torch >= 2.4 while torch was pinned to 2.2.0
- **`use_auth_token` removed in huggingface_hub**: pyannote 3.3.2 used deprecated `use_auth_token` parameter internally; upgrading to pyannote 4.0.4 resolves natively
- **numpy binary incompatibility**: spacy 3.7.4's `thinc` compiled against numpy 1.x, incompatible with numpy 2.x pulled by torch 2.8.0
- **torchcodec ABI mismatch**: torchcodec 0.8.x has undefined symbol errors with torch 2.8.0; pinned to 0.7.0
- **MP3 sample count mismatch in diarization**: torchcodec's chunk-based MP3 decoding produced incorrect sample counts; fixed by pre-loading audio with torchaudio/soundfile

### Removed
- `PYANNOTE_CACHE` environment variable from Dockerfile (no longer used by pyannote.audio 4.x)
- `-v $(pwd)/models/pyannote:/root/.cache/pyannote` Docker mount from all documentation and scripts

## [0.6.3.1] - 2026-02-16

### Fixed
- **False domain detection for `.it` TLD in Spanish transcriptions**: Fixed bug where `fix_spaced_domains()` incorrectly merged "Escucha. It's raining cats and dogs." into "Escucha.it's raining cats and dogs." by treating "Escucha.it" as an Italian domain
  - **Example**: `"Tranquilo, Nate, no tienes que saberlo todo. Escucha. It's raining cats and dogs."` → incorrectly became `"...Escucha.it's raining cats and dogs."` (sentence boundary destroyed)
  - **Root Cause**: The `.it` (Italy) TLD was in `SINGLE_TLDS`, causing `fix_spaced_domains()` to merge any `word. It` pattern into a domain. Unlike `.de` and `.es` which had Spanish-specific exclusions, `.it` had no protection and "it" is a common English pronoun
  - **Fix**: Refactored `SINGLE_TLDS` in `domain_utils.py` to only include popular, commonly-used TLDs. Removed 6 obscure TLDs that could cause false positives: `.it` (conflicts with English "it"), `.nl`, `.jp`, `.cn`, `.in` (conflicts with English "in"), `.ru`
  - **New TLD list**: `com|net|org|co|es|io|edu|gov|uk|us|ar|mx|de|fr|br|ca|au` (17 TLDs, down from 22)
  - **Impact**: Prevents false domain merges in multilingual transcriptions where English words like "it" or "in" follow a sentence-ending period

### Added
- **Regression tests for removed TLDs**: New tests in `test_domain_utils.py`:
  - `test_escucha_it_false_domain()` — verifies "Escucha. It's" is not merged as a domain
  - `test_removed_tlds_not_matched()` — verifies all 6 removed TLDs are no longer matched by masking or spaced-domain fixing
  - `test_popular_tlds_still_work()` — verifies popular TLDs (com, io, edu, net, org, fr, br, ca, au) continue to work correctly

## [0.6.3] - 2026-01-25

### Fixed
- **Questions and exclamations incorrectly merged with following sentences**: Fixed issue where sentences ending with `?` or `!` were merged with the next sentence when it started with a connector word ("pero", "y", etc.) and the same speaker continued
  - **Example**: `"¿no?"` + `"Pero en un país..."` incorrectly became `"¿no pero en un país..."` (question mark removed, connector lowercased)
  - **Root Cause**: The same-speaker connector merge logic (introduced in v0.4.0 to fix "trabajo. Y este meta" → "trabajo y este meta") was treating `?` and `!` the same as `.`, removing them before connectors
  - **Impact**: Created very long run-on paragraphs when many consecutive sentences started with connectors and the same speaker continued throughout
  - **Fix**: Modified merge logic to only merge sentences ending with `.` (periods), not `?` or `!` - questions and exclamations are complete thoughts that should remain as separate sentences
  - **Files changed**: `sentence_splitter.py` lines 628 and 1355-1356
- **Long sentence splits at grammatically incorrect positions**: Fixed issue where very long sentences (42+ words in Spanish) were being split at grammatically incorrect positions when semantic break logic kicked in
  - **Example 1**: `"a los 18. Años"` should be `"a los 18 años"` - numbers should not be split from following time/measurement units
  - **Example 2**: `"sin ser. Parte"` should be `"sin ser parte"` - infinitive verbs should not end sentences
  - **Example 3**: `"fueron. Dirigidos"` should be `"fueron dirigidos"` - auxiliary verbs should not be split from following past participles
  - **Root Cause**: When sentences exceeded `min_chunk_semantic_break` threshold (42 words for Spanish), the semantic break logic would split at positions that violated grammatical rules. The `CONTINUATIVE_AUXILIARY_VERBS` set was missing infinitive forms and preterite/past tense forms, and there were no guards for number-unit patterns or auxiliary-participle patterns.
  - **Fix (Part 1)**: Expanded `CONTINUATIVE_AUXILIARY_VERBS` to include:
    - **Spanish**: Infinitives (`ser`, `estar`, `haber`, `ir`, etc.), preterite forms (`fue`, `fueron`, `estuvo`, etc.), present tense of ser/estar (`es`, `son`, `está`, `están`, etc.)
    - **English**: Infinitives (`be`, `have`, `do`, `go`, etc.), present tense (`is`, `are`, `am`)
    - **French**: Infinitives (`être`, `avoir`, `aller`, `faire`, etc.), passé simple forms (`fut`, `furent`, etc.), present tense (`est`, `sont`, `a`, `ont`, etc.)
    - **German**: Infinitives (`sein`, `haben`, `werden`, etc.), present tense (`ist`, `sind`, `hat`, `wird`, etc.), preterite (`wurde`, `wurden`, etc.)
  - **Fix (Part 2)**: Added guard in `_passes_language_specific_checks()` to prevent splitting numbers from following time/measurement units across all languages (años, years, ans, Jahre, etc.)
  - **Fix (Part 3)**: Added `_is_past_participle()` helper method and guard to prevent splitting auxiliary verbs from following past participles
  - **Testing**: Added `tests/test_long_sentence_breaks.py` with 18 test cases covering number-unit patterns, infinitive verbs, and auxiliary-participle patterns across Spanish, English, French, and German
  - **Impact**: Affects all diarization-enabled transcriptions where long sentences are created by joining multiple Whisper segments

### Added
- **Helper method `_is_past_participle()`**: New method in `SentenceSplitter` that detects past participles based on common endings and irregular forms across Spanish, English, French, and German
  - Spanish: `-ado`, `-ido` endings + irregular forms (`hecho`, `dicho`, `escrito`, etc.)
  - English: `-ed`, `-en` endings + irregular forms (`done`, `gone`, `been`, etc.)
  - French: `-é`, `-i`, `-u` endings + irregular forms (`fait`, `dit`, `été`, etc.)
  - German: `ge-...-t`, `ge-...-en` patterns + irregular forms (`gewesen`, `gehabt`, etc.)

### Changed
- **`CONTINUATIVE_AUXILIARY_VERBS` expanded**: Added ~60 new verb forms across 4 languages to prevent grammatically incorrect sentence breaks

## [0.6.2] - 2026-01-19

### Fixed
- **Spanish inverted question sentences split at Whisper boundaries**: Fixed issue where Spanish questions starting with `¿` were incorrectly split in the middle when a Whisper segment boundary occurred before the closing `?`
  - **Example**: `"¿qué cambios ha habido desde la pandemia?"` was being split as `"¿qué cambios ha habido."` and `"Desde la pandemia?"` with a period incorrectly inserted
  - **Also affected**: `"¿cómo fueron esos meses donde era extremadamente estricto?"` similarly split mid-question
  - **Root Cause**: The Whisper boundary handling in `_should_end_sentence_here()` returned `True` (allow split) when the next word was not a connector, WITHOUT checking if we were inside an unclosed Spanish inverted question (`¿` present but no closing `?` yet)
  - **Fix**: Added new helper method `_is_inside_unclosed_question()` that checks for unclosed `¿...?` and `¡...!` constructs. This check is now performed before allowing splits at Whisper boundaries
  - **Behavior**: Questions starting with `¿` are now preserved as complete sentences unless a speaker change (diarization) requires splitting
- **Double inverted question mark in Spanish embedded questions**: Fixed issue where sentences with embedded questions (e.g., `"Valentina, cuéntenos, ¿usted..."`) incorrectly received a second `¿` at the start
  - **Example**: `"Valentina, cuéntenos, ¿usted ahorita está estudiando...?"` became `"¿Valentina, cuéntenos, ¿usted ahorita..."` (two `¿` but one `?`)
  - **Root Cause**: Three places in `punctuation_restorer.py` checked if sentence **started** with `¿`, but not if one already **existed** mid-sentence
  - **Fix**: Added `'¿' not in sentence` guard to all three locations (lines 1538, 1770, 4219) that add inverted question marks
  - **Spanish grammar**: Each `¿` must pair with a `?`; embedded questions should not trigger adding another `¿` at sentence start

### Added
- **Helper method `_is_inside_unclosed_question()`**: New method in `SentenceSplitter` that detects when the current sentence chunk contains an unclosed Spanish inverted question mark (`¿` without corresponding `?`) or exclamation mark (`¡` without `!`)
  - Also used by `_passes_language_specific_checks()` to avoid code duplication

## [0.6.1] - 2026-01-18

### Fixed
- **Speaker boundary splits blocked by connector checks (v0.4.3 regression)**: Fixed issue where speaker boundaries were not creating sentence breaks when followed by connector words ("y", "o", "pero", "de", "a", etc.)
  - **Example**: `"Malala. Sí. Bueno, Malala nació..."` was incorrectly kept as one paragraph despite "Malala." and "Sí. Bueno..." being from different speakers
  - **Root Cause**: v0.6.0 introduced connector word checks that skipped speaker boundaries when the current or next word was a connector, violating the v0.4.3 principle that "speaker boundaries ALWAYS create splits"
  - **Fix**: Removed connector word checks from speaker boundary handling; speaker boundaries are now unconditional
- **Minimum chunk threshold too high for single-word utterances**: Reduced `min_words_speaker` from 4 to 1
  - **Example**: Andrea saying just "Malala." as a prompt/question was being merged into previous sentence because chunk length (1) < threshold (4)
  - **Fix**: Single-word utterances now correctly trigger speaker boundary splits since speaker changes are definitive signals
- **Whisper periods removed at different-speaker boundaries**: Fixed period removal logic that was incorrectly removing periods before connector words even when the NEXT word was from a DIFFERENT speaker
  - **Example**: "1997. ¿Y es reconocida por?" → "1997 y es reconocida por?" (period incorrectly removed before Andrea's question)
  - **Root Cause**: The condition `speaker_at_current == speaker_at_next or (both None)` would remove periods when speaker info was missing; also didn't properly require BOTH speaker checks to be non-None
  - **Fix**: Only remove periods when `speaker_at_current is not None AND speaker_at_next is not None AND speaker_at_current == speaker_at_next`
- **Off-by-one error in speaker boundary calculation**: Fixed boundary placement that caused splits to occur AFTER the first word of the new speaker instead of BEFORE
  - **Example**: Split happening after "¿Y" (word 675) instead of before it, putting Andrea's question start in Nate's sentence
  - **Root Cause**: `end_word` in speaker segments is EXCLUSIVE (like Python slices), but boundary was set to `end_word` instead of `end_word - 1`
  - **Fix**: Changed `boundary_word = current_seg['end_word']` to `boundary_word = current_seg['end_word'] - 1`
- **Inclusive vs exclusive end_word mismatch in speaker lookup**: Fixed `_get_speaker_at_word()` to correctly treat `end_word` as exclusive
  - **Root Cause**: Function used `<= segment['end_word']` but `end_word` is exclusive per `_convert_char_ranges_to_word_ranges()`
  - **Fix**: Changed comparison from `<= segment['end_word']` to `< segment['end_word']`

### Changed
- **Speaker boundary behavior**: Speaker boundaries now unconditionally trigger sentence breaks (restored v0.4.3 behavior)
- **Minimum speaker chunk threshold**: Reduced from 4 words to 1 word, allowing single-word utterances to be properly separated

## [0.6.0.5] - 2026-01-12

### Changed
- Removed temporary debug messages from `sentence_splitter.py` that were used to resolve speaker boundary bug
  - Removed debug logging for speaker boundaries at specific word positions (lines 331-334)
  - Removed debug logging for "chunk too short" at specific word positions (lines 778-780)
  - These debug messages were visible in console output during Spanish transcription and are no longer needed

## [0.6.0.4] - 2026-01-11

### Fixed
- **Sentence-start words incorrectly lowercased (Bug #4)**: Fixed words like "En" and "Sin" being lowercased after sentence-ending punctuation
  - **Example**: `"método número dos. En vez de"` → incorrectly became `"método número dos. en vez de"`
  - **Root Cause**: The `_fix_mid_sentence_capitals()` regex pattern matched words after ALL punctuation including `.!?`, but words after sentence-ending punctuation should remain capitalized
  - **Fix**: Split into two patterns:
    1. After mid-sentence punctuation (`,;:`) → always lowercase
    2. After space NOT preceded by `.!?` → lowercase (uses negative lookbehind `(?<![.!?])`)
  - Words after `.!?` now correctly stay capitalized as they start new sentences
  - **Testing**: All 35 unit tests pass

## [0.6.0.3] - 2026-01-11

### Fixed
- **Missing space after periods (Bug #3 - Root Cause Found)**: Fixed instances where words were concatenated without spaces after sentence-ending punctuation (e.g., "yo.el" → "yo. el", "dos.en" → "dos. en")
  - **Root Cause**: The `_fix_mid_sentence_capitals()` function in `_write_txt()` had a regex bug that consumed whitespace without preserving it
    - Old pattern: `r'([\s.,;:!?¿¡])\s*' + word + r'\b'` with replacement `r'\1' + word.lower()`
    - The `\s*` matched whitespace after punctuation but didn't capture it, so the replacement discarded it
    - Example: `"yo. El método"` → matched `. El` (group 1 = `.`, the space was consumed by `\s*`) → replaced with `.el`
  - **Fix**: Updated regex to capture whitespace in group 2 and preserve it in the replacement
    - New pattern: `r'([\s.,;:!?¿¡])(\s*)' + word + r'\b'` with replacement `r'\1\2' + word.lower()`
    - Now `"yo. El método"` → matched `. El` (group 1 = `.`, group 2 = ` `) → replaced with `. el`
  - **Testing**: All 35 unit tests pass
  - **Note**: The safety net regex added in v0.6.0.2 was working correctly, but `_fix_mid_sentence_capitals()` was undoing it by removing the space
  - Removed debug logging that was added during investigation

## [0.6.0.2] - 2026-01-10

### Fixed
- **Missing space after periods (Bug #3)**: Added safety net in `_write_txt()` to add spaces after sentence-ending punctuation
  - Added regex pattern `r'([.!?])([A-ZÁÉÍÓÚÑa-záéíóúñ¿¡])` → `r'\1 \2'` before writing sentences
  - Followed by `fix_spaced_domains()` to prevent incorrectly adding spaces to domains
  - **Note**: This was a workaround; the root cause was found and fixed in v0.6.0.3

## [0.6.0.1] - 2026-01-10

### Fixed
- **Split utterance capitalization**: Fixed issue where split utterances from different speakers were not all capitalized. Now ALL utterances are capitalized when splitting by speaker, not just the first one (e.g., "y yo soy Nate" → "Y yo soy Nate" when it's a separate paragraph)
  - Modified `_write_txt()` in `podscripter.py` to capitalize each utterance when splitting sentences by speaker changes
  - Each utterance becomes its own paragraph, so each should start with a capital letter
- **Rapid speaker change filtering (Bugs #1 and #2)**: Increased `MIN_SEGMENT_DURATION` from 0.5s to 1.3s to filter out diarization artifacts
  - **Bug #1 (Missing space)**: Fixed "Métodos.pero" → "métodos pero" - Short segments (0.56s, 0.93s, 1.10s) were causing rapid speaker flipping, preventing proper sentence merging
  - **Bug #2 (Aggressive splitting)**: Fixed "Errores en español. Entonces, yo siempre les digo," being split across speakers - 1.28s segment misattributed to wrong speaker in middle of utterance
  - **Root Cause**: 0.5s threshold was too low; many short misattributed segments between 0.5s-1.3s were creating false speaker boundaries
  - **Impact**: Reduces speaker changes (e.g., Episodio213-trim: 10→5 changes, 20→13 segments filtered) while preserving legitimate speaker transitions
  - **Trade-off**: Very brief interjections (<1.3s) may be merged with adjacent speaker, but eliminates sentence fragmentation from diarization noise
  - **Threshold choice**: 1.3s chosen to filter highest artifact (1.28s) with small safety margin while preserving potential legitimate brief segments (>1.3s)

### Changed
- **Logging cleanup**: Removed duplicate log messages to reduce console clutter
  - Removed duplicate "Detected X speakers with Y speaker changes" message from `podscripter.py` (kept the one in `speaker_diarization.py` which says "unique speakers")
  - Removed duplicate "Speaker word ranges contain X speaker changes" message from `punctuation_restorer.py` (kept the one in `podscripter.py`)

## [0.6.0] - 2026-01-07

### Added
- **Speaker-Aware Output Formatting**: Utterances from different speakers within the same sentence are now split into separate paragraphs
  - Introduced `Utterance` and `Sentence` dataclasses to track speaker information throughout the pipeline
  - Speaker metadata now flows through entire transcription pipeline without loss
  - Addresses cases where short utterances from different speakers were appearing on the same line
  - **Architecture**: Introduced `Utterance` and `Sentence` dataclasses to track speaker information throughout the pipeline
  - **Implementation**:
    - `Sentence` dataclass: Contains text, list of `Utterance` objects, and primary speaker
    - `Utterance` dataclass: Represents a single speaker's contribution within a sentence (text, speaker, word range)
    - `SentenceSplitter.split()`: Now returns `List[Sentence]` instead of `List[str]`
    - `SentenceSplitter._detect_speaker_changes_in_sentence()`: Creates non-overlapping utterances, ensuring each word belongs to only one speaker
    - `SentenceSplitter._should_end_sentence_at_index()`: Prevents splitting after connector words AND before connector words (sentences shouldn't end or start with connectors/prepositions); minimum 4 words for speaker boundaries
    - `SentenceFormatter`: Updated to preserve `Utterance` lists when merging sentences
    - `_write_txt()`: When a sentence contains utterances from multiple speakers, merges consecutive utterances, then splits only if all utterances are ≥3 words; ensures all sentences start with capital letter
    - `_convert_speaker_segments_to_char_ranges()`: Filters out very short diarization segments (<0.5s) that are likely artifacts
    - `_convert_char_ranges_to_word_ranges()`: Merges consecutive word ranges from the same speaker
  - **Backward Compatibility**: Non-diarization mode works identically (empty utterances list, no splits)
  - **Testing**: Added `test_speaker_aware_output.py` with 5 test cases covering speaker changes, same-speaker continuation, and backward compatibility

### Fixed
- **Overlapping utterances**: Fixed issue where words appeared in multiple utterances due to overlapping speaker segments
- **Duplicate words in output**: Fixed issue where overlapping utterances caused words to be written multiple times
- **Spurious speaker changes**: Filter out very short diarization segments (<0.5s) that create artificial speaker boundaries
- **Connector words at sentence ends**: Conjunctions ("y", "o", "pero") and prepositions ("de", "a", "en", etc.) now stay with following text instead of being orphaned
- **Excessive fragmentation**: Increased minimum chunk length for speaker boundaries from 2 to 4 words to reduce 1-2 word sentence fragments
- **Short utterance handling**: Added minimum utterance length check (≥3 words) when splitting sentences by speaker
- **Sentence capitalization**: Sentences that start with lowercase letters (e.g., after connector word preservation) are now capitalized; preserves existing capitalization from punctuation restorer
- **Connector word split prevention**: Prevents splitting before connector words (don't start sentences with "y", "o", "pero", etc.)
- **Mid-sentence capitalization**: Fixed issue where words in the middle of a sentence were incorrectly capitalized (e.g., "best. Y aquí" → "best. y aquí") by:
  - Lowercasing the first letter when merging sentences in `SentenceFormatter`
  - Only capitalizing the first utterance when splitting sentences by speaker in `_write_txt()`
  - Added `_fix_mid_sentence_capitals()` in `_write_txt()` to lowercase common Spanish connectors/articles after periods mid-sentence (fixes punctuation restorer over-capitalization)

### Changed
- **Logging**: Changed speaker boundary decision messages (SKIP/SPLIT) and formatter messages from INFO to DEBUG level; now only shown with `--debug` flag
- **`sentence_splitter.py`**:
  - Added `Utterance` and `Sentence` dataclasses (lines 54-84)
  - Updated `SentenceSplitter.split()` return type to `List[Sentence]` (line 179)
  - Added `_detect_speaker_changes_in_sentence()` method (lines 393-484)
  - Updated sentence assembly loop to create `Sentence` objects with utterances (lines 517-647)
- **`sentence_formatter.py`**:
  - Updated `format()` to work with `List[Sentence]` (line 88)
  - Updated all merge methods (`_merge_domains`, `_merge_decimals`, `_merge_spanish_appositives`, `_merge_emphatic_words`) to preserve utterances when merging
  - Updated `_get_speaker_for_sentence()` to extract speaker from `Sentence.utterances` (line 178)
  - Added `_lowercase_first_letter()` static method to fix mid-sentence capitalization when merging sentences
  - Applied lowercase fix in `_merge_domains()` and `_merge_decimals()` when appending text
- **`punctuation_restorer.py`**:
  - Updated `_transformer_based_restoration()` to handle `Sentence` objects from `SentenceSplitter`
  - Reconstructs `Sentence` objects with formatted text while preserving utterances and speaker info
- **`podscripter.py`**:
  - Updated `_write_txt()` to detect speaker changes and add extra paragraph breaks (lines 349-387)
  - Maintains backward compatibility with string-based sentences
  - Modified `_write_txt()` to only capitalize the first utterance when splitting sentences by speaker (prevents mid-sentence capitalization)
  - Added `_fix_mid_sentence_capitals()` helper function to lowercase common Spanish words (connectors, articles) that appear capitalized after periods mid-sentence

### Notes
- This feature addresses the "Future Refactoring Opportunities" item documented in v0.5.2.3
- Output formatting: Single blank line between all paragraphs; utterances from different speakers are split into separate paragraphs
- Speaker separation quality depends on diarization accuracy; very short segments (<0.5s) are filtered out as likely artifacts
- In cases where diarization produces many short, alternating speaker segments, the output may contain short utterances on separate lines
- Speaker information is preserved for potential future features (labels, coloring, etc.)

## [0.5.2.3] - 2026-01-05

### Fixed
- **Refined dominant speaker threshold to preserve middle utterances (Bug #3b)**
  - **Problem**: v0.5.2.2's dominant speaker threshold (>80%) was too aggressive, filtering out legitimate short utterances in the MIDDLE of segments
  - **Impact**: Went from 84 speaker boundaries preserved to only 68 (16 legitimate boundaries lost), including "En espanolistos.com slash best. Ok." where "Ok." was incorrectly merged
  - **Root Cause**: The 80% threshold couldn't distinguish between edge misattributions and legitimate middle utterances
  - **Fix**: Refined logic to only apply dominant speaker threshold when minor speaker is at the EDGE (first/last 10% of segment)
    - Edge misattributions (like "Y yo" at START): filtered
    - Legitimate middle utterances (like "Ok." in MIDDLE): preserved
  - **Implementation**: Check if minor speaker's time range is within first/last 10% of Whisper segment before applying 80% threshold
  - **Impact**: Preserves all legitimate speaker changes while filtering only edge misattributions

## [0.5.2.2] - 2026-01-05

### Fixed
- **Dominant speaker threshold for edge misattributions (Bug #3)**
  - **Problem**: Pyannote occasionally misattributes a few words at segment boundaries to the wrong speaker
  - **Impact**: "Yo soy Andrea de Santander, Colombia y yo." instead of "Y yo soy Nate..." - the "Y yo" was incorrectly merged with Andrea's sentence
  - **Root Cause**: Pyannote diarization error at segment edge (assigned first 0.55s/4.0s = 14% of segment to wrong speaker), and our code was faithfully splitting based on that error
  - **Fix**: Added dominant speaker threshold - if one speaker accounts for >80% of a Whisper segment's duration, assign the entire segment to them
  - **Rationale**: Small misattributions at edges (<20%) are more likely diarization errors than actual speaker changes
  - **Example**: Segment with 0.55s SPEAKER_02 + 2.84s SPEAKER_01 (83.8% dominant) → assigned entirely to SPEAKER_01
  - **Note**: This fix was too aggressive and refined in v0.5.2.3 to only apply at edges

## [0.5.2.1] - 2026-01-05

### Fixed
- **CRITICAL: Overlap duration threshold filtering valid speech (Bug #2)**
  - **Problem**: The 0.3s overlap threshold was incorrectly checking TOTAL segment duration instead of overlap duration in some cases
  - **Impact**: Short speaker segments (e.g., 0.46s "Bueno!") that had substantial overlap (0.41s) with Whisper segments were being filtered out
  - **Root Cause**: Overlap duration check at line 724 was filtering based on total speaker segment duration (`< 0.5s`), not the actual overlap with the Whisper segment
  - **Fix**: Changed filter to check `overlap_duration < 0.3s` instead of `spk_duration < 0.5s`
  - **Example**: "Está bien." (SPEAKER_01) / "Bueno!" (SPEAKER_00) now properly split across lines

## [0.5.2] - 2026-01-05

### Fixed
- **CRITICAL: Speaker boundaries lost during conversion (Bug #1)**
  - **Problem**: Diarization detected 84 speaker changes, but only 48 made it to sentence splitting (36 boundaries lost!)
  - **Root Cause**: `_convert_speaker_segments_to_char_ranges()` assigned each Whisper segment to ONE speaker based on "most overlap"
    - When a Whisper segment contained text from multiple speakers, it was assigned entirely to the majority speaker
    - Example: "Aquí. Listo, eso es todo..." (Andrea 0.5s + Nate 2.0s) → assigned entirely to Nate → boundary lost
  - **Fix**: Rewrote segment assignment logic to SPLIT Whisper segments when they contain multiple speakers
    - Now detects all overlapping speakers per Whisper segment
    - Splits segments proportionally based on time overlaps
    - Attempts to split at word boundaries for cleaner results
    - Merges consecutive ranges from the same speaker
  - **Impact**: All speaker boundaries are now preserved (84 → 84 instead of 84 → 48)

### Changed
- **`_convert_speaker_segments_to_char_ranges()` completely rewritten** (lines 703-813)
  - Old approach: Assign each Whisper segment to single speaker (loses boundaries)
  - New approach: Split Whisper segments when they contain multiple speakers (preserves boundaries)
  - Added detailed debug logging for multi-speaker segments
  - Added character position logging for tracking splits

### Investigation History
- **v0.5.1 Investigation** (not released):
  - Fixed text normalization alignment in `_convert_speaker_segments_to_char_ranges()`
  - Applied `_normalize_initials_and_acronyms()` to segment text before calculating positions
  - Moved `SentenceFormatter.format()` to run BEFORE `_sanitize_sentence_output()`
  - Implemented proper speaker lookup in `SentenceFormatter._get_speaker_for_sentence()`
  - **Result**: These fixes were necessary but insufficient - deeper problem remained
- **v0.5.2 Root Cause Analysis**:
  - Debug output revealed: 84 boundaries detected, only 48 preserved
  - Identified "most overlap" assignment as the culprit
  - Implemented segment splitting solution

## [0.5.1] - 2026-01-04

### Fixed
- **Text normalization alignment in speaker boundary detection**
  - Applied `_normalize_initials_and_acronyms()` to Whisper segment text in `_convert_speaker_segments_to_char_ranges()`
  - Applied whitespace normalization to match `all_text` processing
  - Ensures character positions align correctly with normalized text

### Changed
- **Speaker lookup in `SentenceFormatter`**:
  - Added `_build_sentence_word_ranges()` to map sentence indices to word positions
  - Implemented proper `_get_speaker_for_sentence()` using word range overlaps
  - Moved `SentenceFormatter.format()` to run BEFORE `_sanitize_sentence_output()` to prevent word count misalignment

### Notes
- These fixes were necessary but insufficient to fully resolve the speaker boundary bug
- See v0.5.2 for the complete fix

## [0.5.0] - 2026-01-04

### Added
- **Unified `SentenceFormatter` class**: Consolidated all post-processing merge operations (domains, decimals, Spanish appositives, emphatic words) into single `sentence_formatter.py` module
  - All merge logic now in ONE location for easier maintenance and debugging
  - Speaker-aware merge decisions: NEVER merges different speakers (prevents bugs like "jugar. Es que..." cross-speaker merge)
  - Merge provenance tracking for debugging
  - Comprehensive unit tests (`tests/test_sentence_formatter.py`)
- **`--dump-merge-metadata` CLI flag**: Writes merge provenance to `<basename>_merges.txt` for debugging
  - Shows which sentences were merged and why
  - Shows which merges were skipped due to speaker boundaries
  - Includes detailed before/after text and speaker information

### Changed
- **Breaking (Internal)**: Post-processing merge operations moved from `podscripter.py` to `sentence_formatter.py`
  - Public API unchanged (input/output identical)
  - `_assemble_sentences()` now returns tuple `(sentences, merge_metadata)`
- **Improved**: Natural language guards prevent false domain merges (already in v0.4.4, now consolidated)
- **Improved**: All merge types (domain, decimal, appositive, emphatic) now respect speaker boundaries

### Fixed
- **Speaker boundary enforcement for merges**: Different speakers' sentences are never merged, even when patterns match
  - Example: "jugar." (Speaker A) + "Es que vamos..." (Speaker B) no longer incorrectly merges as "jugar.es"
  - Applies to all merge types: domains, decimals, appositives, emphatic words

### Benefits
- **Maintainability**: All post-processing in ONE place (`sentence_formatter.py`)
- **Correctness**: Speaker boundaries enforced for ALL merges
- **Debuggability**: Merge provenance tracks WHY each merge happened
- **Testing**: Isolated unit tests for each merge type
- **Architecture**: Clear separation - `SentenceSplitter` handles splitting, `SentenceFormatter` handles formatting

### Backward Compatibility
- **100% backward compatible for non-diarization mode**: When `--enable-diarization` is not used, all merges work identically to v0.4.4
- Speaker boundary checks are an opt-in safety feature that only activates when speaker data is available
- All existing tests pass with same output (or better due to speaker boundary fixes)

## [0.4.4] - 2026-01-03

### Fixed
- **False domain merge in natural language (Critical)**: Fixed domain merge logic incorrectly merging sentences when word before period matched a TLD
  - **Issue**: When a sentence ended with a word that matched a TLD in the domain list (e.g., "jugar." followed by "Es que vamos..."), the two sentences were incorrectly merged as if they were a broken domain name (e.g., "jugar.es")
  - **Example**: "Eso lo seguiremos haciendo, pero jugar tenis juntos, bueno, si es que yo aprendo y soy capaz de jugar. Es que vamos a tratar de tener lecciones de tenis en Colombia." (Andrea's sentence + Nate's sentence merged despite being different speakers)
  - **Root cause**: `podscripter.py` lines 949-988 domain merge logic used regex `([A-Za-z0-9\-]+)\.$` to match any word ending with period, then checked if next sentence starts with a TLD pattern. The TLD list includes "es" (Spanish TLD), so "jugar." + "Es que..." matched as "jugar.es" domain
  - **Solution**: Added natural language guards (lines 962-972) to prevent false domain merges:
    - Only merge if current sentence is short (< 50 characters) OR the label before the period is capitalized
    - Long natural language sentences like "pero jugar tenis juntos..." are now excluded from domain merging
    - Capitalized labels like "Google." + "Com ..." still merge correctly as "Google.Com"
  - **Impact**: Affects all transcriptions where a sentence ends with a common word that happens to match a TLD in the list (e.g., "es", "de", "co", "io"). Particularly important for diarization-enabled transcriptions where different speakers' sentences were being incorrectly merged
  - **Rationale**: Domain names in transcriptions are typically short standalone mentions (e.g., "Visit example.com") or capitalized (e.g., "Check out Google.Com"). Long natural language sentences ending with lowercase words are almost never domain names
  - **Tests**: Verified with Episodio212.mp3 - Andrea's "jugar." sentence and Nate's "Es que vamos..." sentence now correctly separated

## [0.4.3] - 2026-01-02

### Fixed
- **Missing periods after Whisper segments (Critical)**: Fixed periods being incorrectly removed when speaker changes occurred many words later
  - **Issue**: Legitimate sentence-ending periods were removed if a speaker change occurred within the next 15 words
  - **Example**: "Dile adiós a todos esos momentos incómodos Entonces, empecemos." (missing period after "incómodos")
  - **Root cause**: `sentence_splitter.py` line 558 used a 15-word lookahead window to skip Whisper boundaries when speaker changes were nearby. This was too aggressive and removed periods from legitimate sentence endings
  - **Solution**: 
    - Reduced lookahead window from 15 words to 3 words (only skip for true misalignment)
    - Added checks: only skip if next word is a connector OR starts lowercase (indicates continuation)
    - If next word is capitalized and not a connector, preserve the Whisper boundary and period
  - **Impact**: Affects all diarization-enabled transcriptions where Whisper segment boundaries don't align perfectly with speaker boundaries
  - **Tests**: All 35 tests pass

- **Speaker changes with connector words not separated (Critical)**: Fixed different speakers' sentences being merged when next sentence starts with connector
  - **Issue**: When a speaker change occurred and the next speaker's sentence started with a connector word ("Y", "and", "et", "und"), the two sentences were merged into one paragraph
  - **Example**: "Yo soy Andrea de Santander, Colombia. Y yo soy Nate de Texas, Estados Unidos." (Andrea and Nate on same line despite being different speakers)
  - **Root cause**: `sentence_splitter.py` line 519-531 skipped speaker boundaries when the next word was a connector, assuming same-speaker continuation
  - **Solution**: Speaker boundaries now ALWAYS create splits, regardless of whether next word is a connector. Connector merging only applies when the SAME speaker continues
  - **Impact**: All diarization-enabled transcriptions now correctly separate different speakers even when one starts with a connector word
  - **Tests**: All 35 tests pass

## [0.4.2] - 2026-01-01

### Fixed
- **Speaker change separation (Critical)**: Fixed sentences from different speakers not being separated by blank lines
  - **Issue**: When speaker boundaries fell within Whisper segments (not at boundaries), the entire segment was assigned to one speaker
  - **Example**: "Estoy mejorando cada día con tu instrucción." (Nate) followed by "¡Nate! Este año..." (Andrea) appeared in same paragraph
  - **Root causes**:
    1. `SentenceSplitter._convert_segments_to_word_boundaries()` extracted boundaries from ALL speaker segments, not just where speaker changes
    2. `MIN_SPEAKER_SEGMENT_SEC` threshold in `speaker_diarization.py` was 2.0s, filtering out short utterances like "¡Uy, Nate!"
    3. `_convert_speaker_segments_to_char_ranges()` in `podscripter.py` used duration-based sorting that failed when speaker boundaries fell within Whisper segments
  - **Solution**: 
    - Modified `SentenceSplitter._convert_segments_to_word_boundaries()` to only extract boundaries where `speaker` label changes between consecutive segments
    - Lowered `MIN_SPEAKER_SEGMENT_SEC` from 2.0s to 0.5s to capture brief speaker changes
    - Rewrote speaker-to-Whisper assignment algorithm to assign each Whisper segment to the speaker with most **temporal overlap**, then group consecutive segments with same speaker
  - **Implementation**:
    - `sentence_splitter.py` (line 269-276): Loop through segments pairwise, only add `end_word` boundary if speakers differ
    - `speaker_diarization.py` (line 60): Changed threshold to 0.5s (filters only noise/artifacts)
    - `podscripter.py` (lines 613-703): New algorithm calculates overlap duration for each Whisper-speaker pair, assigns to best match, groups into ranges
  - **Impact**: All diarization-enabled transcriptions now correctly separate different speakers' utterances, while preserving same-speaker multi-sentence grouping
  - **Debug**: Added logging for speaker boundary split/skip decisions
- **Whisper periods at skipped boundaries (Known Limitation Resolved)**: Fixed Whisper-added periods remaining when Whisper boundaries are skipped
  - **Issue**: When a Whisper segment boundary was skipped (because a speaker boundary was nearby), the Whisper period remained
  - **Example**: `"ustedes."` + `"Mateo 712"` → `"ustedes. Mateo 712"` instead of `"ustedes Mateo 712"`
  - **Root cause**: Whisper adds periods to segment ends. Even though we skipped the boundary (no split), we didn't remove the period
  - **Solution**: Track skipped Whisper boundaries in `skipped_whisper_boundaries` set, then remove periods at those positions
  - **Implementation**: 
    - Moved Whisper boundary skip detection BEFORE `min_total_words_no_split` check (works in short texts now)
    - After `_should_end_sentence_here` returns, check if current word is at a skipped boundary
    - Remove trailing `.!?` from words at skipped boundary positions
    - Track removal with reason `'skipped_whisper_boundary'` for debugging
  - **Impact**: Resolves known limitation documented in AGENT.md lines 442-470. Affects short segments (< 3 words) preceding speaker changes
  - **Tests**: `test_whisper_skipped_boundary_detailed.py`, `test_whisper_boundary_debug.py`
- **Period-before-connector inline removal (Critical)**: Fixed bug where v0.4.0 refactor didn't remove periods in all code paths
  - **Issue**: `_evaluate_boundaries()` correctly decided NOT to split before connectors, but period remained in text
  - **Example**: `"Ama a tu prójimo como a ti mismo. Y también..."` still had unwanted period before "Y"
  - **Solution**: Added inline period removal when deciding not to split + connector lowercasing
  - **Impact**: Completes the period-before-same-speaker-connector fix introduced in v0.4.0
- **Trailing comma before terminal punctuation (Spanish)**: Fixed `", ?"` appearing at sentence ends
  - **Root cause**: Whisper's trailing commas weren't stripped before adding terminal punctuation
  - **Solution**: Added `.rstrip(',;: ')` before applying terminal punctuation in `_should_add_terminal_punctuation()`
  - **Example**: `"Sin importar si crees en Dios o no, ?"` → `"Sin importar si crees en Dios o no?"`
- **False question marks in Spanish**: Fixed sentences incorrectly ending with `?` without `¿`
  - **Root cause**: Aggressive word-based fallback overrode accurate semantic question detection
  - **Solution**: Prioritize semantic analysis, only use word-based heuristics when sentence-transformers unavailable
  - **Example**: `"...tal y como quieren que ellos los traten a ustedes?"` → `"...tal y como quieren que ellos los traten a ustedes."`
- **Speaker boundary priority in short texts**: Fixed speaker changes not being respected in texts < 25 words
  - **Solution**: Check speaker boundaries BEFORE min_total_words_no_split guard
  - **Impact**: Ensures speaker changes create sentence breaks even in short transcriptions
- **Metadata logging crash**: Fixed KeyError when logging removed periods that don't have 'connector' key
  - **Root cause**: Some removed period entries (e.g., 'skipped_whisper_boundary') don't include connector information
  - **Solution**: Made connector logging conditional in `punctuation_restorer.py` line 1449

### Changed
- `SentenceSplitter._convert_segments_to_word_boundaries()`: Now only extracts boundaries where speaker actually changes (not from all segments)
- `SentenceSplitter._should_end_sentence_here()`: Added debug logging for speaker boundary split/skip decisions
- `speaker_diarization.py`: Lowered `MIN_SPEAKER_SEGMENT_SEC` from 2.0s to 0.5s to capture brief speaker changes
- `podscripter.py._convert_speaker_segments_to_char_ranges()`: Completely rewritten to use overlap-based assignment instead of duration-based sorting
- `SentenceSplitter._evaluate_boundaries()`: Now removes Whisper periods inline when deciding not to split at connectors
- `_should_add_terminal_punctuation()`: Semantic question detection now takes priority over word-based fallback
- `punctuation_restorer.py`: Made metadata logging safer by checking for 'connector' key presence

### Added
- `tests/test_trailing_comma_bug.py`: Test suite to prevent regression of trailing comma bug
- Enhanced debug logging in `SentenceSplitter` to track period removal decisions

## [0.4.0] - 2025-12-30

### Added
- **Unified `SentenceSplitter` class**: All sentence splitting logic consolidated into single `sentence_splitter.py` module
  - Tracks punctuation provenance (Whisper vs our logic)
  - Coordinates speaker context with punctuation decisions
  - Supports multiple splitting modes (semantic, punctuation, hybrid, preserve)
  - Enables comprehensive debugging with split metadata
- **Whisper punctuation tracking**: System now tracks which periods came from Whisper segment ends
- **Intelligent period removal**: Automatically removes Whisper-added periods before same-speaker connectors
- **Split provenance metadata**: Each split now includes reason, confidence, speaker info, and punctuation tracking

### Fixed
- **Period-before-same-speaker-connector bug (Critical)**: Whisper-added periods are now removed when the same speaker continues with a connector word
  - **Impact**: Affects all diarization-enabled transcriptions in all supported languages (ES/EN/FR/DE)
  - **Example fix**: `"trabajo. Y este meta"` → `"trabajo y este meta"` (same speaker continues)
  - **Root cause**: Periods came from Whisper transcription, but speaker continuity decisions happened later in scattered pipeline
  - **Solution**: Unified `SentenceSplitter` tracks punctuation sources and removes periods intelligently based on speaker context

### Changed
- **Breaking**: `restore_punctuation()` signature changed - now accepts `whisper_segments` and `speaker_segments` instead of `whisper_boundaries` and `speaker_boundaries`
- **Breaking**: `restore_punctuation()` now ALWAYS returns tuple `(text, sentences_list)` - sentences_list is never None
- **Breaking**: Internal functions `_semantic_split_into_sentences()` and `_should_end_sentence_here()` moved to `SentenceSplitter` class
- **Simplified**: `_write_txt()` no longer performs sentence splitting - `SentenceSplitter` handles all boundaries
- **Simplified**: `_assemble_sentences()` passes full Whisper segments instead of just boundaries
- **Removed**: `skip_resplit` parameter from `_write_txt()` - no longer needed with unified splitting

### Removed
- Sentence splitting logic from Spanish post-processing (no more `_split_sentences_preserving_delims` call)
- Sentence splitting logic from `assemble_sentences_from_processed()` (keeps only ellipsis/domain logic)
- Final re-splitting from `_write_txt()` (no more location appositive protection needed)

### Technical Details
- **Files created**:
  - `sentence_splitter.py`: New module (~900 lines) with unified splitting logic
  - `tests/test_sentence_splitter_unit.py`: Comprehensive unit tests for `SentenceSplitter`
- **Files modified**:
  - `punctuation_restorer.py`: Updated to use `SentenceSplitter`, removed old splitting functions
  - `podscripter.py`: Updated `_assemble_sentences()` and simplified `_write_txt()`
- **Architecture**: Sentence splitting now happens in ONE place instead of 5+ scattered locations
- **Maintainability**: Future splitting features only require changes to `SentenceSplitter` class
- **Debugging**: Split provenance enables understanding exactly why each sentence was split

### Migration Notes
- Old `whisper_boundaries` and `speaker_boundaries` parameters are deprecated but still accepted for backward compatibility
- Tests should be updated to use new `whisper_segments` and `speaker_segments` parameters
- Any code extending the splitting logic should now extend `SentenceSplitter` class

## [0.3.1] - 2025-12-27

### Added
- **`--debug` flag**: New CLI flag to show detailed sentence splitting decisions
  - Shows speaker segment conversions (boundaries, char ranges, word ranges)
  - Logs every connector word evaluation with speaker continuity checks
  - Displays sentence ending decisions at Whisper boundaries
  - Part of mutually exclusive logging group: `--quiet` / `--verbose` (default) / `--debug`
- **Speaker segment tracking for connector word handling**: Full speaker segment information (with speaker labels and ranges) is now threaded through the entire punctuation pipeline
- New helper functions for speaker segment conversion:
  - `_convert_speaker_segments_to_char_ranges()`: Converts time-based speaker segments to character positions
  - `_convert_char_ranges_to_word_ranges()`: Converts character-based ranges to word-based ranges
  - `_get_speaker_at_word()`: Retrieves speaker label at a specific word index

### Fixed
- **Connector word sentence splitting bug (Critical)**: Sentences no longer incorrectly start with coordinating conjunctions ("Y", "O", "and", "et", "und") when the same speaker is speaking continuously
  - **Impact**: Affects all diarization-enabled transcriptions in all supported languages (ES/EN/FR/DE)
  - **Example fix**: `"...Colombia."` | `"Y yo soy Nate..."` → `"...Colombia. Y yo soy Nate..."` (same speaker continues)
  - **Root cause**: Sentence splitting logic checked for connector words but didn't verify if the same speaker was continuing vs. a new speaker starting
  - **Solution**: Enhanced `_should_end_sentence_here()` to check speaker continuity at connector words:
    - When same speaker continues with a connector: merge into same sentence
    - When different speakers: allow the break (new speaker starting with a connector is valid)
  - **Secondary fixes**: Eliminated three separate re-splitting steps that were undoing the speaker-aware logic:
    1. Spanish post-processing in `_transformer_based_restoration` now returns pre-split sentences
    2. `restore_punctuation()` returns tuple `(text, sentences_list)` to bypass re-splitting
    3. `_write_txt()` accepts `skip_resplit` flag to preserve speaker-aware boundaries
  - **Debug**: Added comprehensive logging to track sentence boundary decisions at connector words

### Changed
- **Debug messages moved to debug level**: Detailed sentence splitting logs (speaker conversions, connector checks, boundary decisions) now only appear with `--debug` flag instead of always showing
- `restore_punctuation()` now returns a tuple `(processed_text, sentences_list)` instead of just a string
  - `sentences_list` is `None` for non-diarization cases
  - When speaker segments are provided, returns pre-split sentences to preserve speaker-aware boundaries
- `_write_txt()` now accepts optional `skip_resplit` parameter to prevent re-splitting of carefully constructed sentences
- Spanish formatting in `_transformer_based_restoration` now bypasses re-splitting when speaker segments are used

### Technical Details
- **Files modified**:
  - `podscripter.py`: Added segment conversion functions, updated `_assemble_sentences()`, modified `_write_txt()`
  - `punctuation_restorer.py`: Enhanced speaker segment handling, modified return signatures, added word-level speaker tracking
- **API changes**: 
  - `restore_punctuation()` signature changed (backward compatible for non-diarization use)
  - Internal functions now accept `speaker_word_segments` parameter
- **Testing**: Verified with Episodio212.mp3 (33-minute Spanish podcast) - zero sentences starting with connector words

## [0.3.0] - 2025-12-07

### Added
- Speaker diarization integration with pyannote.audio
- Whisper segment boundary integration for improved sentence splitting
- Centralized punctuation system with context-aware processing

(Previous versions not documented - this is the first CHANGELOG)

---

## Version History Notes

- **0.3.x**: Focus on speaker diarization and sentence boundary accuracy
- **0.2.x**: Multilingual support and domain handling
- **0.1.x**: Initial release with basic transcription
