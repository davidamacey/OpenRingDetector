---
description: Choose the vision model that describes clips and checks them for accidents.
---

# Descriptions and accidents

A vision model writes a sentence about each clip and checks it for an accident or damage. It also tells each day, and each visit of a vehicle or person you named, in a few sentences. It is optional, and off unless you set up at least one of these in `.env`:

| Name | Settings | Where the pictures go |
| --- | --- | --- |
| `local` | `VLM_URL` (including `/v1`, for example `http://host.docker.internal:8000/v1` for a server on the same computer), `VLM_MODEL`, and `VLM_API_KEY` if it needs one. An OpenAI-compatible server whose model accepts pictures and tool calling. | Your server |
| `claude` | `ANTHROPIC_API_KEY`; `ANTHROPIC_MODEL` chooses the model. | Anthropic |
| `openai` | `OPENAI_API_KEY`; `OPENAI_MODEL` chooses the model. | OpenAI |

`LLM_PROVIDER` names who is asked, in order, comma separated, for example `local,claude`. Left empty, every one that is set up is asked in the order `local`, `claude`, `openai`, until one answers.

## Choose them on the Setup page

**Clip descriptions** on the Setup page change this without editing `.env` or restarting: the order (up and down buttons), which ones are asked, the model of each, and the local server's address. Each has a **Test** button that sends one small made-up picture (never a camera's) and shows the answer, the time it took or what went wrong. The page shows when each last worked or failed and which one wrote the newest descriptions.

The choices are kept in the database and the worker reads them again within 15 seconds; a model or address left as `.env` has it keeps following `.env`. Keys are never entered, stored or shown in the web app: it only says whether `.env` has one, and its name.

## When one does not answer

When one provider is off or does not answer (a local model server that is stopped, say), the clip goes to the next one at once. The clip waits, without losing a try, only when every provider is away. The **Setup** page then says since when the model is not answering and how many clips wait, and they are described, newest first, when it is back. A clip the model cannot make sense of is given up after three tries.

## Days and visits

The counts, visits and times of a day are written by the app itself. The sentences come from the model, which reads the stored descriptions of the day's clips, never the pictures. It is asked once every clip of that time is described, and again if a late clip arrives. A summary that names a time that is not in its notes is thrown away.

For clips from before you set up a model, the **Setup** page has a button that describes the last 14 days.

## What leaves your home

**With Claude or OpenAI, a contact sheet of the clip is sent to Anthropic or OpenAI**, with whoever is in it, and a short note listing what was detected, including the names you gave. For the days and visits, the names, times and descriptions are sent too. They charge for it. A later provider in the list gets the pictures when an earlier one fails. To keep pictures at home, turn the cloud ones off on the Setup page, set `LLM_PROVIDER=local`, or leave both keys empty.

The model runs after the other alerts are sent, so a slow model delays nothing else.
