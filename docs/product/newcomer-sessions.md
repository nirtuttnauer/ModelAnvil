# Watching a newcomer use ModelAnvil

Five people who have not used ModelAnvil each get the same four tasks. We watch
where they stop. The tasks say what the person wants to achieve and never which
button does it, so the screens have to show the way.

This page prepares a session. Nobody is contacted before the project owner agrees
to it and to who may be asked.

## Prepare the practice workspace

It runs on one computer, in a throwaway folder that is deleted when it stops. The
messages and models in it are made up. Stand-ins do the training and the
answering, so a build takes about a minute and nothing leaves the computer.

```sh
.venv/bin/python scripts/e2e_server.py --newcomer     # prints an email and a password
cd web && npx vite build && VITE_API_URL=http://127.0.0.1:8765 VITE_LIVE_URL=http://127.0.0.1:8767 \
  npx vite preview --host 127.0.0.1 --port 4173 --strictPort
```

Open `http://127.0.0.1:4173`, sign in and stay on the first screen. Stop and start
the server between two people, so each finds the same workspace. It holds:

| Model | Result | Used in |
|---|---|---|
| `support-sorter` | 26 of 30 right, the base model 17: better, and live | tasks 2 and 4 |
| `shop-questions` | 21 of 30 right, the base model 19: no clear difference | task 3 |

## Before the session

Read this to the person, in their language:

> We are testing the program, not you. There are no wrong answers, and nothing you
> do here can break anything. All the messages are made up, so please don't type
> anything private. I write down where you get stuck and how long it takes, without
> your name. You can stop at any time, and you can ask me to throw the notes away.
> Is that all right? Please say out loud what you are looking for as you go.

Begin only after a yes. Do not record sound, screen or face.

## The tasks

Hand over one task at a time, exactly as written.

<!-- tasks:start -->

### Task 1

A small shop gets many messages. Some are about payments, some about getting into
an account and some about things that do not work. You would like a computer to put
each message in the right pile. Get ModelAnvil started on making that for you. You
are done when it is working on it by itself.

### Task 2

Somebody made `support-sorter` last week and says it is good. Before you believe
it, you want to read the questions it was checked with, and see one it got wrong.

### Task 3

Somebody else made `shop-questions`. Tell me in your own words: should the shop
start using it? What makes you say that, and what would you do next?

### Task 4

The shop has decided to use `support-sorter`. Find out what it says about this
message: "I was charged two times". Then show me what you would send to the person
who writes the shop's app, so that the app can ask it too.

<!-- tasks:end -->

## While they work

- Say nothing about the screen. If they ask, answer "What would you try?"
- After three minutes without progress, offer to go on to the next task. That task
  counts as not completed.
- Any hint counts as help, and a task done with help is not a completed one.

## What to write down

One row for each task. Write what happened on the screen, never a name, an
employer, a voice or anything private the person typed.

| Person (1 to 5) | Task | Completed without help | Minutes | First place they looked | Where they stopped or turned back | Their words for what they were looking for |
|---|---|---|---|---|---|---|

What counts as completed:

| Task | Completed when |
|---|---|
| 1 | a build is running or waits for the person to check its test |
| 2 | they see the questions and point at a wrong answer |
| 3 | they say that it is not clearly better than the base model, or that the test cannot tell |
| 4 | they read out the model's answer and show the address or the example code |

A problem that two people meet is fixed, or accepted with a written reason. Keep
the filled-in table outside this repository until its problems are turned into
changes, and link each change to the rows behind it.
