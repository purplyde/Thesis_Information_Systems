# Pilot technical diagnosis

## EXAONE

All 60 original requests carried the system instructions in the HTTP body, but the saved template-rendered input omitted that system message. Only 25–70 prompt tokens were consumed in the zero-shot condition instead of the full task/definition prompt. Thus the original EXAONE pilot cannot verify the intended configuration. The initial token-budget-only full-delivery check missed this; its three review flags have been invalidated and the original review was archived.

The embedded EXAONE template uses continue in its initial system iteration. Under the installed template engine that iteration's output is discarded. A control-flow-equivalent template without continue produces byte-identical outputs to the intended original Jinja2 rendering for all 60 saved requests. No instruction, definition, demonstration or native thinking marker was changed. The notebook now asserts every study message appears in the rendered prompt before inference.

The timed-out request generated over 2500 tokens at ~21.5 tokens/s until cancellation. No out-of-memory error is in its log. The exact unfinished output is not available in the saved nonstreaming response, so a whitespace/repetition loop cannot be asserted. Its 120-second timeout remains an original recorded outcome. Corrected live pilot verification is running; timeout and token budgets unchanged.

## GPT-OSS

Four prompt-only requests returned HTTP 500 after generation, not a network failure or memory error. Server logs show a native final header of the form `<|channel|>final <|constrain|>commentary<|message|>` followed by a JSON answer. The installed GPT-OSS parser accepts the optional formatting header in schema-enforced final messages, but its unconstrained final rule expects `<|channel|>final<|message|>` directly. This mismatch raises the server error. Usage is missing for those attempts and stays unknown.

An isolated parser patch accepts the same optional header in unconstrained final messages. It changes parsing only: no grammar, schema constraint, semantic prompt, artifact, reasoning setting or decoding budget is added. Original backend is retained for unaffected models. CUDA build succeeded and the native GPT-OSS template/parser tests pass, including the formerly rejected final-format header. Live pilot verification is queued sequentially after EXAONE. Original request records remain intact. No final test data or commercial API inference used.

Corrected EXAONE live server input includes the system instructions (1739 tokens on the first zero-shot validation request, versus 70 in the original). Its full corrected pilot is still running. GPT-OSS corrected pilot is queued behind it. No timeout/token-budget changes.
