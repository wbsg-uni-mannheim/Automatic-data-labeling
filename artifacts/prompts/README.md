# Prompts

The workflow uses two prompts: one to label pairs with the teacher, one to relabel them in post-processing. The other files hold the prompts of the additional tests.

## Teacher labeling

[`entity_matching_labeling_prompt.txt`](entity_matching_labeling_prompt.txt) asks the teacher whether a record pair refers to the same real-world entity and returns a JSON decision.

## Post-processing relabeling

[`entity_matching_relabel_prompt.md`](entity_matching_relabel_prompt.md) reviews each labeled pair with a precision-oriented prompt. The conservative decision drives the relabel and drop variants. [`review_system_prompt.txt`](review_system_prompt.txt) is the same prompt as the plain text file that `scripts/post_processing/relabel_three_phase_generated_labels_batch.py` reads.

## Additional tests

| File | Used for |
|---|---|
| [`geoer_sg_use_case_prompt.txt`](geoer_sg_use_case_prompt.txt) | System message that states the intended match definition for GeoER-SG (use-case prompt row of Table 2). The user message is the standard one. |
| [`prompt_variants.md`](prompt_variants.md) | Three alternative wordings of the labeling prompt. |
| [`confidence_prompt.txt`](confidence_prompt.txt) | Labeling prompt that also asks for a confidence score. |
