# LLM training work: moved to the SEMA project

The work that lived in this folder, training and optimising local language
models on the procedural knowledge of emergency agencies (laws, emergency
plans, standard operating procedures), moved on 2026-12-24 to a project of
its own:

**SEMA: Safety and Emergency Model Adaptation**

## Why it moved

The work is not limited to AEGIS. SEMA is about emergency- and
safety-related language models that run locally and offline, and it is meant
to serve several of the author's emergency-related projects:

| Consumer | State |
|---|---|
| AEGIS expert agents | the origin of the work; the existing material was written for them |
| Instructions to call-takers in a PEMEA–ESInet node | intended; nothing built yet |
| Machine-learning sign-language transcription | intended; nothing built yet |

A separate project also keeps this repository, the AEGIS proof of concept,
focused on the multi-agent decision-support system itself.

## What this means for AEGIS

- AEGIS keeps running on general language models through its existing
  providers. Nothing in the AEGIS code depended on this folder.
- Local models for the AEGIS expert agents remain future work; that work now
  happens in SEMA, with AEGIS as its first consumer.
- The last state of this folder that was committed here is at commit
  `e5a69e3`. Work done after that commit was never committed in this
  repository; it exists in SEMA only.

## Where to find it

SEMA is kept in a private repository of the author (`sema`). Ask the author
for access.
