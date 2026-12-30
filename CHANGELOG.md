# Changelog

All notable changes to ModelAnvil are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and ModelAnvil uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Each release is a `vX.Y.Z` tag; see [Versions and releases](CONTRIBUTING.md#versions-and-releases) for how one is cut.

Numbers in parentheses are pull requests.

## [Unreleased]

### Added

- A model can suggest labels in a labeling room. It reads your question, your rules and what the team already settled, and what it is not sure about comes first. Press Enter to accept, a number key to correct, or answer many alike texts at once with the odd ones set apart. Results show how often the model was right where nobody had seen its suggestion, and it can write a rule for labels it mixes up. You choose the model, and the window says what leaves this computer. Texts only, for now. (429)
- Label is a new page where a team labels together: images, SVG drawings, video, audio and text, in one room. Drop files, ask one question and add labels. Answer from the keyboard, or press "Label together" so everyone sees the same item and the answers open once all have answered. Items the team sees differently wait to be talked about, a remark can become a rule for everyone, and settled labels download as JSONL, CSV or COCO, or become examples for a model. (423)
- Delete examples from Data and a whole project from Settings, with all their files. You see the list first. Examples that models learned from ask whether the models may stay without them, examples that are still needed name what needs them, and a project asks an owner to type its name. Other projects never change. (406)
- Settings shows what the project stores: every kind of data, where it is, how long it stays, how many items there are and where to delete it. Shortening a limit first says how many items it removes. You can also have builds nobody uses deleted after 30 to 365 days; Home names them a week before, and this is off until you turn it on. (405)
- Settings, "Where files are kept", moves models and other large files to a folder you choose, for example on an external drive, and back. Every file is copied and checked first, and the old ones are deleted only after a restart on the new folder. The database and your settings stay on the computer. While the drive is unplugged ModelAnvil opens and says so, and builds wait and carry on when it is back. In a source checkout, `python manage.py move_files` does the same. (427)
- A training run shows what happens inside the model while it learns: the error around it as a landscape with the gradient as an arrow, whether a step also helps on examples it does not train on, and what each layer learns. One sentence says if the training is getting anywhere. Measuring takes about 5% of the time, at most a minute in a short run, and never changes the model. (421)
- Every model you build has one page: its live version, test results, all versions and the one thing to do next, with the records behind each version in a closed section. Models lists what you built apart from downloaded models, and links to a build from before open the new page. (388)
- On the page of a built model you can type a message and see its answer, copy a working Python or curl request, and go back to the version that was live before. The page says which version answered, and that a desktop address works only on this computer while ModelAnvil is open. (394)
- The page of a built model tells its history in plain sentences: how many examples and corrections each version learned from, how it scored, and for every change of the live version who made it, which version it replaced and why. Scores stand side by side only when both versions answered the same questions; where the test changed, a line says so. (401)

### Changed

- One training example can have up to 512 tokens on an Apple Mac with 32 GB of memory or more, and up to 256 with 24 GB for the small model. Before, it was 128 everywhere, and other computers keep that. The limit you see in Fine-tune, in the build plan and in the check of your own examples is the one training uses on your computer, and a run that needs more free memory than there is stops before it starts. (425)
- A build leaves out or rewrites examples from the teacher model that are too long to train on, counted in tokens. Before, one long example, common in Hebrew, stopped the whole build at training. (425)
- Fine-tuning on a GPU skips a calculation after each step that was thrown away, which is about a fifth of a step's work. The trained model is the same. (425)
- The comparison after a fine-tune takes messages of up to 4,096 characters. Longer than 1,024 used to be left out of it without a word. (425)
- The menu has a sixth page, Label. Reviewers and viewers have it too. (423)
- A new model no longer goes live without asking you. After the test, its page shows the score, says that better than the base model is not always good enough, and lets you choose. You can still tick "Put it live without asking me" before the build starts. The API and the build plan have the same default; send `deploy: "if_better"` to keep the old one. (417)
- Approving a blind test that you checked less than half of says how many cases nobody looked at and what that means for the score. The result says how many cases a person checked. (417)
- The first step of Get started no longer stops when the starter model for training is missing. It says which model is needed and how big it is, and the owner allows the download once with a button. Setting `MODELANVIL_PUBLIC_MODEL_DOWNLOADS` to `1` still downloads without asking, and `0` never downloads. (416)
- In Hebrew, Spanish and German, the build plan, the steps and notes of a build, the check of your own examples, the Playground's tools and the windows for registering a tokenizer or a model version no longer mix in English. (413)
- The first version of a model can be deleted after later versions were built. The window used to say it was deleted while it stayed. A build that something still needs now says what needs it, and can't be deleted until then. (406)
- Deleting a chat also deletes its comparisons and pictures, and deleting an uploaded file works. Files that something else uses stay, and the answer names what uses them. Deleting a draft version of examples removes its upload too. Unpairing a home computer removes its work files, and old ones go while it runs. (406, 410)
- Home, Models, Data, Playground and Inbox use one word for each idea in all four languages: model, version, examples, test, live and build. Adding a model from Hugging Face picks the latest version and a computer by itself, tools in the Playground start with the prepared choices, and IDs and fingerprints are under Technical details. (400)
- Home shows your milestones, and the Playground its hand-over from a model page, in all four languages. (400)
- The guide on Home and Get started follows the build that ended last, so one that just stopped is no longer hidden behind an older result. (400)
- On a server install, long chat answers no longer hold up everything else. Two of them used to stop every other request until they ended, and the server cut any answer after 60 seconds. Up to 16 requests are now answered at once, and the server no longer cuts long ones. Several large data files sent together are checked one after another in each server process, so they don't fill the server's memory. (420)
- Checking a dataset for private text and near duplicates is about nine times faster: 10,000 rows take about 5 seconds instead of 47, and the same rows are kept and removed. On a server, the largest files used to stop with an error after 60 seconds and now finish. (396)
- A model you build is shown by the name you gave it and its version in every list, picker, report and message, instead of the technical name from training. You can rename it on its page, and apps keep calling the same name. Files and passports keep the technical name and show yours beside it. (397)
- Get started is one guide from the first check of the computer to a running build. Choose an example, a file of yours or a description, see the plan and the test, start, and read when to come back. The timer and the sample that taught a sign-off are gone, and a chat is optional. (391)
- An open Home page asks the server for much less: each thing once when it opens, and about 2 requests every 10 seconds instead of 11 while nothing happens. The header's processor and memory figures refresh every 15 seconds, and every 5 while their panel is open. (422)
- Home shows the guide's current step until a build has started, in place of its own description form. The step is read from the server, so another browser does not start you over. (391)
- The menu has five pages: Home, Models, Data, Playground and Inbox. Everything else is under Advanced, which you turn on in Settings; if you already used one of those tools, they stay in your menu. Every old address still opens. (386)
- Home shows one next step and four everyday actions. A build's next step is on the build's own page. (386)
- Signing in opens Home instead of Fine-tune. (386)
- Reviewers and viewers can open Models from their menu. They see the models that are there, without the controls to add one. (386)
- The audit history names who acted in every event: the person, the key and who created it, the connected agent and who connected it, or the worker. Work ModelAnvil does by itself says why. Events from before this say "Not recorded" when nobody was stored, and email addresses show only to administrators. New events hold the ID of a deployment, not its name. In the API, each event has a new `actor` object. (383)
- A second build with the same name no longer replaces the model your apps use. It starts a new model with its own name for apps, such as `support-sorter-2`, unless you say it is the next version. (382)
- OpenCode's models are no longer called open because of their name. Only models on a reviewed list with a link and a date are, and every other one is shown as unknown. (377)
- Every build asks who writes its examples: a model on this computer, or one outside it, with the provider, what it receives and whether it may learn from it. The choice is saved with the build, and a restart or a missing model never swaps it. Before, a build used a connected model by itself when one was allowed. Starting a build through the API or an agent now needs `teacher_model`: `this_computer`, or an id from the plan's `teachers`. (364)
- A described build writes its blind test first, so you can approve it minutes after the start and leave. The start says how long to stay, the build says when the test should be ready, and training examples are written while it waits for you. It never trains before you approve, and leaves out training examples that repeat a corrected case. Builds that already started keep their order. (365)
- One rule decides whether a model is better, in builds, evaluation reports, the CI gate, agent tools and passports: at least 30 cases answered by both models and an exact paired test below 0.05. The result is better, worse, no clear difference or too few cases. Before, a build could say "Training clearly helped" on a 2-case lead. Results of older builds are worked out again from their saved cases. (341)
- Described builds write a blind test of at least 30 cases on top of the training examples, and the plan shows both counts and the extra time. A build deploys by itself only when its result is better; a sorting build that was held back can be used anyway after a notice that names the result, and the history shows a person chose it. (341)
- The build scorecard explains its result in a sentence with a next step, shows a 95% range for both scores, and says who wrote the test and how it was run. Evaluate, Overview and the training report use the same words, and "slightly better" is gone. (341)
- Model passports (now version 2) carry the build's blind test. Version 1 passports still verify. (341)
- A mistake of a model that sorts messages is corrected in the Inbox by picking the right label, instead of typing it. A reply that is none of the model's labels says so. Models that write replies keep the editor, and an error now shows beside the answer it is about. (381)

### Fixed

- When a new version that you try on part of the traffic (experimental) goes live by itself, the audit history now has an event that says when and why. Before, only promotions by hand were recorded. (430)
- A model import or a dataset download whose worker stopped for good now ends as failed, or cancelled if you had cancelled it. It used to look like it was still running forever, and a download kept its share of the budget. A download can then be resumed from what it had already checked. Other kinds of work, such as evaluations and document jobs, also close properly when the app gives up on a lost worker. (419)
- Get started ticks a step only when it is done. When a build starts before this computer is ready, the step says that training waits for it. (416)
- The Inbox has one name in each language, in the menu and in every sentence that mentions it. (416)
- In Hebrew, Spanish and German, the warning about labels that look alike names the right labels when a label contains "and", and decimal numbers in a build's notes follow the language. (416)
- A build from your own examples no longer learns and tests the same sentence when only the greeting or the ending differs, such as "Hi, I need a receipt" and "I need a receipt. Thanks". It keeps one of each, so a file that repeats itself gives a smaller and more honest test. The check of the file, new test cases and corrections use the same rule. (415)
- The Playground, learning from an app's traffic, the team page, the check of a file of examples and the recommended models are now in all four languages. Many of their texts were left in English. (411)
- Adding a picture, or saving a chat that has one, on an installation without the picture component now says what to install. It used to end in a server error. (411)
- Home calls only the version your apps get now live. Before, every version that had ever been live said so, and a version you had decided about still waited for your choice. The notice on a model's page goes away as soon as you choose to stay with the live version. (409)
- Every workspace you connected with a key stays in the Organization menu after a reload, so you can go back to one without its key. With two tabs on two workspaces or projects, each tab stays on its own when you reload it. If its workspace was disconnected in another tab, it moves to a connected one and says so. (408)
- Right after a switch to another workspace, pages wait for its project instead of asking for data without one. (408)
- `change_secrets_key` says when a connection was saved under an old example secret and which command makes it work again. (408)
- A small teacher model that answers the first question of a build with something other than a list no longer ends the build. It is asked again in a simpler form, up to three times. (412)
- Writing the examples and the blind test of a build waits less between answers: access is checked again when an answer is complete, before it is used, and every half second while it is written, instead of at every word. With a connected model that answers at once, a test of 100 cases took 16 seconds instead of 32. Streamed answers are still checked at every word. (403)
- Home holds one place until it knows your next step, instead of showing one card and swapping it for another. (400)
- Home no longer offers a separate comparison for a version that a build made while its builds are still loading. (400)
- The Playground says so when the model it was opened with cannot answer, instead of "selected and ready". (400)
- "Build a model" is centered in its button on a phone. (400)
- The Settings menu scrolls in a low window or on a phone, so its last items, such as disconnecting the browser, can be reached. (404)
- The audit history shows what the clean-up service removed as soon as it opens, without changing its filters. Opening the Inbox no longer removes expired failures without an entry; it hides them, and the clean-up service removes them and writes it down. (389)
- Opening Workflows and moving on before it loaded no longer brings you back to Workflows. (386)
- On the sign-in screen, choosing "Join your team" or "Sign in" quickly no longer jumps back to creating an account. (386)
- A correction in the Inbox can no longer put a blind test case, or a near copy of one, into training. The refusal names the case and says how to add the message to the next version of the test. Before, the build dropped such a row later without a word to the person who corrected it. (381)
- Evaluations can be scored on PostgreSQL servers again. Every attempt answered with a server error in 0.2.0 and 0.2.1. Reviewing arena answers and labels, and recipe runs with an optional dataset, had the same fault. (374)
- A chat answer through OpenCode that is stopped for taking too long always says so. (374)
- Preparing a CSV or JSON file on the Data page without a group field divides its rows between training, validation and test. Before, the whole file went to one of them, and about one file in five went entirely to validation or test, which left nothing to train on. The preview says when rows are split one by one, so you can choose a group field for rows that belong together. A source of any format that is too small to divide, such as one document, now always goes to training. Datasets you already prepared stay as they are; prepare the file again to divide it. (407)
- Describing the same model twice no longer stops the second build when training starts. The name of its dataset was already taken. (362)
- A build that was stopped at a bad moment always carries on: after its process was killed between uploading its examples and saving that, after days of sleep in the middle of a question, after the clock was set back, and after the disk was full. It used to fail with an unrelated or internal error, or could never be carried on. (362)
- `manage.py run_local` starts a service again when it stops, after a growing delay, instead of stopping everything. (362)
- Pages no longer load with parts missing on a busy computer when the local web server was started by a script other than `manage.py`. It kept only 10 connections waiting and macOS refused the next one; every start now keeps up to 128. (393)
- A build's time counts only work. Sleep, waiting for you, waiting for a busy computer and time when ModelAnvil was closed are shown apart as waiting time. (362)
- A build says it is running as soon as it is picked up, not after the teacher model's first answer, and a build that waits for a busy computer writes one line to the log when the wait is over instead of an error for every try. (362)
- Agents can upload CSV training data: the columns are chosen with `message_column` and `answer_column`. Before, every CSV upload through the agent tools was refused. Two builds with the same name no longer stop at Train because their datasets share a name. (366)
- A training file with blank answers can be used after one click that removes those rows, and a file with a message column beside a label column is mapped by itself. (366)
- Restoring a workspace archive no longer refuses a good archive because a stored time fell in the first thousandth of a second. The larger the workspace, the more likely this was. Archives you already have restore too. (360)
- The mark that shows a job is a preview now follows the server's own list of supported jobs, so both always agree. (380)
- When the check before training refuses a build, the build now says why, for example that its examples are too long. Before, it only said that the check did not approve the run. (380)
- The build plan shows what one real build in Spanish, German and Hebrew did, and that no fluent reader has checked the test messages yet. (380)
- Cancelling a training just as ModelAnvil stops no longer blocks local training for good. Before, the cancelled run kept the only training slot, even after a restart, and every new run was refused with "0 free matching worker slot(s)". (368)
- Cancelling a build now also stops its training. Before, the training job kept running, and carried on after a restart, for a model nobody would use. (358)
- Opening a page that lists models, previewing a training run or exporting a model no longer writes a full temporary copy of each trained model to the disk just to check it. With a 1.7B model that was about 3.4 GB each time. Lists check that the files are there; every load still checks all their bytes. (347)
- Copies that are needed to load a model are written one at a time, only when they fit and leave up to 2 GB free, and copies left behind by a stopped process are removed on macOS and Linux. (347)
- Playground names a trained model it cannot use and says why, instead of saying there are no trained models. (347)

### Added

- When a new version is finished, the model's page says at the top that it waits for a choice and which version your apps get until then, with a button to the result and the choice. (402)
- Change the key that protects saved connections without connecting anything again: Settings, **Key for saved connections** in the desktop app, `modelanvil.py change-key` on a self-hosted server, and `manage.py change_secrets_key` elsewhere. It says for each connection whether it moved, can be run again if it was stopped, and leaves earlier backups and model passports valid. New installations get a separate key for this. [Changing the key](docs/engineering/changing-keys.md) (399)
- A model's page has everything it takes to improve it. Learn from mistakes lists its corrections, opens the report behind each one and takes older saved examples you assign to it. Plan the next version shows what is new and what stays, and asks about contradictions before you start. The finished version is shown beside the live one, with every case that became right or wrong and how many corrections it learned, and you choose which one your apps get. (395)
- The audit history also shows changes to who may do what: creating, changing and deleting an API key, inviting someone, accepting or withdrawing an invitation, giving, changing or removing a role in the workspace, a team or a project, and access between projects. Events hold roles and ids, not addresses or key values. Administrators of the workspace see them. (392, 399)
- A model can learn from its mistakes. Corrections from the Inbox now belong to the model that gave the answer, and the API builds its next version from them: a plan first shows what is new, what stays and which corrections contradict earlier rows, and nothing starts before those are settled. The new version trains on the earlier rows plus the chosen corrections, and is scored against the version that is live, on the same blind test. It never goes live by itself. When a person chooses it, it must answer a test case first, and the name, keys and settings your apps use stay the same. See [Next versions](docs/engineering/next-versions.md). (385)
- Delete a build with everything it made: its examples, training, model, blind test, saved answers and access key, and their files. You see the list first, with what stays and why. A model that apps use is never deleted, and your own dataset stays unless you tick it. A deletion that stops halfway carries on. (398)
- Model memory is on for everyone. Each time a deployment starts serving another version, ModelAnvil writes down which version it was, when and how it went live, who did it, what it was trained on and its test scores. For a version that learned from the Failure inbox it also keeps up to 12 of those questions and answers, each cut to 200 characters. That text is kept for the project's retention period (30 days unless you change it), counted from the moment the version went live, and is then removed. The other facts stay until the deployment is deleted, up to 100 entries. A deployment that was already live starts with the version it served. The setting `MODELANVIL_EXPERIMENTAL_MODEL_MEMORY` is gone and can be removed. (389)
- A clean-up service keeps the time limits of reported failures, model memory, measurements, saved answers, app feedback and unfinished uploads. It runs in the desktop app and beside `run_local`, and as the `cleanup` service of the Docker setups. Settings > Privacy and data shows when it last ran and whether that worked. A server with its own setup should run `manage.py run_cleanup --loop` next to the API. A shorter time limit now also applies to failures that are already stored. The first clean-up after this update removes everything that is already past its limit, so raise the limit first to keep measurements and model memory text. Reported failures keep the date they were stored with. (384)
- The audit history has an event for every decision about a build: start, approve, resume, cancel and put into use, with the teacher and who receives the text. Saved events stay as written; one retention command removes old ones and says so in the history, and `manage.py check_audit_history` checks it. [Audit history](docs/engineering/audit-history.md) says what the history does and does not prove. (390)
- Every build belongs to one model and has a version number. The API lists your models with each version's score, its test and which one is live, lets you rename a model without changing the name your apps call, and joins two models when you say they are the same. Builds you already have each get their own model and keep their score and deployment. Start a build with `model` to make it the next version; agents can too. (382)
- A model's passport, model card and details page say who wrote the rows it learned from: a teacher model, a person, or a file whose writer was not recorded, with counts that match the data. Each teacher is named with its provider, exact model, license and limits, and the page and day they were read. Unknown terms are shown as unknown, and older passports still verify. (377)
- Each teacher shows its terms before a build starts, with a link: its license, whether it may learn from what you send, and whether its terms limit training another model on its answers. (377)
- Every build says what left this computer: which provider received text, how many requests to write and to check examples, how many failed or were asked again, and when, without the text itself. A build on this computer says nothing was sent, and older builds say it was not recorded. Published model files are listed separately. Also in the API and agent tools as `sent`. (376)
- A check that a build on this computer reaches nothing outside it: `scripts/local_only_build.py` runs a complete build with outside connections refused and names any address that was tried. (376)
- A build checks the computer before it starts and when it is carried on: too little free disk or a teacher that does not answer is refused at once with the reason and the fix, and tight disk space or low memory is a warning. If the disk fills up later, the build waits before training or the blind test and carries on when there is room. (362)
- The desktop app tells you once when a build finishes, stops or waits for you, with a system notification that opens the build. It never shows your examples or labels, and you can turn it off in Settings. In a browser, the tab's title counts the builds that need you. (362)
- The computer stays awake while a build is working, on macOS, Windows and Linux with systemd, and may sleep again as soon as the build ends or waits for you. The screen may turn off. The build says whether the computer is kept awake and what closing a laptop's lid does. (362)
- Build from your own examples: choose a CSV, JSON or JSONL file or a saved dataset beside the description, and the build reads the job and labels from your answers, sets real rows aside for the blind test before anything else, and trains on the rest. A teacher model writes only training rows for labels that have too few, and is never shown a row. Before the start, a check lists rows that are too long, near-copies, contradicting, unanswered or likely to hold private details, with a count, example rows and one next step each; a fix makes a new dataset version, so it can be undone. The build page counts every row: trained on, tested on, written by a teacher, or left out and why. (366, 372)
- Back up your whole workspace into one folder with `python manage.py backup_workspace <folder>`: the database, trained models and every other stored file, each checked while it is copied. It works while ModelAnvil is in use, and a later backup copies only new files. With `--password` everything is encrypted and saved sign-ins are included; without one the secret key is left out and the backup says which sign-ins to set up again. For installations on SQLite. (363)
- Restore a backup with `python manage.py restore_workspace <folder> --into <new folder>`. It builds a new workspace beside the one in use, which is never changed. A damaged, cut-short or altered backup is refused with the reason, and `check_workspace_backup` checks one without restoring it. Jobs that were running are stopped in the restored copy, and a stopped build can be carried on. (369)
- A model built from your own examples can be scored on an approved blind test, so two models answer the same questions. No rows are set aside then, and rows that repeat a test case are left out of training and counted. (373)
- Back up and restore from the desktop app: Settings, **Back up and restore**. Choose a folder once, for example on an external drive, and use a password if you like. ModelAnvil can back up every week when nothing is running, and says so when a backup failed or is late. A restore builds the workspace beside the current one, switches at a restart, and keeps the old one until you remove it. (371)
- Encrypt a self-hosted backup: add `--password` to `backup` or `upgrade`. `restore` asks for it, and a wrong password changes nothing. Backups without a password restore as before. (375)
- An approved blind test is saved as a fixed version that nobody can change, and a later build can be scored on the same questions. Approving an edited test makes the next version. A build leaves out training examples that repeat a case from any earlier test of the same model and says how many, and the scorecard names the test version, how many models it has scored, and when to add fresh cases. (365)
- The blind test of a build is yours: while it waits for approval you see every case, not only ten, and can keep, correct, remove or add cases. Each change is saved as you make it, with the first text and who changed it. A case that copies a training example is refused, and the screen warns below 30 cases. Agents can pass on a person's corrections with `change_build_test_case`. (365)
- A reviewer can check, correct and approve the blind test of a waiting build from the Overview, without the buttons that start, cancel or deploy it. Viewers see the test and cannot change it. The build page, the scorecard and the API name who approved the test and when, and through which connected agent if they used one. (365)
- The About panel of the desktop app shows which key it checks updates with, and that key's fingerprint, so you can compare it with the one in the documentation. (353)
- Label forecast for labeling campaigns: after three scored cycles, the campaign says about how many more reviewed labels it needs to reach its accuracy goal, with a likely range, fitted from each cycle's accuracy. When accuracy is flat, the cycles disagree or the goal is far out of reach, it says so instead of giving a number. Also in the API as `label_forecast`.
- Bring your labels from Label Studio and Argilla: upload a Label Studio JSON export or an Argilla export (2.x records, flattened or Hub datasets, and 1.x Hub datasets) straight into Fine-tune. Only human labels are used, never predictions or suggestions; a ground-truth annotation or a strict majority decides when people disagree, and the preview says how many tasks were left out and why.
- Over-the-air updates you can see: the desktop app shows the update downloading, then "ready to install" with Restart now, Later and the release notes, and how many jobs a restart would stop. If a new version fails to start, the app goes back to the previous one by itself, with the database as it was, and skips that version. Browser tabs left open across a server upgrade offer a reload, server installs show a dismissible "new release" note, and a self-host `upgrade` that fails rolls back its release and database automatically. (282)
- Canary rollouts and model memory for deployments (both experimental and off by default). `MODELANVIL_EXPERIMENTAL_CANARY=1` lets a new version answer a share of live traffic first: it goes live once it has answered as well as the current version, and is rolled back the moment it answers clearly worse. `MODELANVIL_EXPERIMENTAL_MODEL_MEMORY=1` records what each version learned and why it went live (fixes, test scores, canary results), shown on the Failure inbox page.
- The head-to-head benchmark can run the large side through `claude -p` (`--contestant claude-cli`), on a machine signed in to Claude Code, without an API key.
- Describe the model you want: a sentence becomes an editable model spec (job, labels, language, size, device, latency) and a build plan with the base model, training time and steps. Guessed fields are marked, and "Use this plan" fills in the teacher's examples brief.
- Open models through OpenCode: with OpenCode on this computer, the desktop app (or a server with `MODELANVIL_OPENCODE=1`) offers its open models, such as DeepSeek, Qwen and Kimi, and its free ones, in chat and as the teacher for an overnight build. Tick the ones you allow under Privacy and data. ModelAnvil never reads your OpenCode sign-in. The build form now lets you choose the teacher model.
- OpenCode API key: a project administrator can add their own under Settings > Privacy and data to use OpenCode's paid open models without the OpenCode app, also on a shared server whose operator sets `MODELANVIL_OPENCODE_KEYS=1`. ModelAnvil checks the key with OpenCode, stores it encrypted for that project and never shows it again; Remove key deletes it.
- Carry on a stopped build: a build that failed has a "Carry on from here" button that continues at the step that failed and keeps its examples, test cases and dataset. The first build in a new workspace no longer stops at training: what training needs is set up, or refused with the reason, when the build starts.
- Build it overnight: one click from the model spec runs the whole build in the background. A teacher model writes and reviews examples, a blind test is held out (you can approve it first), the model trains, gets scored against its base model on that test, and is deployed under its name only if it clearly did better. The morning scorecard shows every test case side by side. Runs in the desktop app or with `manage.py run_model_builds`.
- Overnight builds on Overview: the page opens with the builds from the last day, the ones that need you first (waiting for test-case approval, or stopped with the reason), then each finished build's verdict, blind-test scores and serving name. "Open" goes straight to the build.
- Agents can build models: MCP tools and `anvil` commands `describe_model`, `start_model_build`, `get_model_build` (waits until it finishes or needs someone), `list_model_builds`, `approve_model_build` and `cancel_model_build`. An agent's build deploys only on a connection allowed to deploy.
- Model passports: every finished training run has a signed card (Ed25519) with its base model, data sources and licenses, evaluation scores against the base model, measured speeds, family tree and known failure cases. Download it as JSON or as a Markdown model card from the run page, check a passport someone sent you, and Hugging Face uploads now include it. Evaluation prompts stay out unless you ask for them.
- Experimental, off by default (`MODELANVIL_EXPERIMENTAL_EXCHANGE=1`): a private model exchange. Share a finished model with the other projects in your organization, browse what they shared under Models > Organization, and use one read-only instead of training your own. A project that uses a shared model can chat with it, evaluate it and train on top of it; the new model belongs to that project and its passport traces back through the shared one.
- Experimental, off by default (`MODELANVIL_EXPERIMENTAL_PUBLIC_MODELS=1` with the exchange on): publish a shared model for anyone who can reach your ModelAnvil. The public passport leaves out failure cases, examples and cost, and every score it claims is re-run by ModelAnvil on the same frozen suite before it counts as checked. Checks last 30 days; `manage.py recheck_public_scores` re-runs stale ones.
- Failure inbox for deployed models: apps report bad answers (checked against what was served), Chat gets a thumbs-down, and a deployment can catch empty, cut-off and looping replies by itself. One click turns each failure into a training example or a regression test, never both, so tests stay fair.
- Self-improving deployments (experimental, off unless `MODELANVIL_EXPERIMENTAL_SELF_TRAINING=1`): on a nightly or weekly schedule a deployment retrains on its failure-inbox fixes, runs the regression gate, and goes live only on a clear win. Otherwise it keeps the current model and says why.
- Head-to-head benchmark for developers (`python -m modelanvil.head_to_head`, a command-line tool outside the app): a sealed, hash-committed test set, a small specialist trained on the task's training data, large models through the Messages API or any chat-completions endpoint, and a report with confidence intervals, a paired test, latency and cost. Round 1 on banking intent routing is in `docs/engineering/head-to-head-benchmark.md`.
- Live teamwork: teammates in a project see each other on screen as they work. Avatars show who is here and on which page; on a shared page you see each person's cursor, clicks and the field they are editing; a teammate's change refreshes your open page with a note saying who changed what. Viewers can watch and be seen but stay read-only. Self-hosted installs run the new `live` service. (270)
- `anvil gate` and the `check_regression_gate` tool: gate a model in CI. A decisive win passes (exit 0), a regression on the whole suite or any slice fails (exit 5), and anything unfinished or too small to call is incomplete (exit 6), never a pass.

- Train on another computer at home (experimental, `MODELANVIL_EXPERIMENTAL_HOME_TRAINING=1` together with `MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=1`). Turn on helper mode on one computer, find it from another under Infrastructure > Home computers and type the pairing code it shows; LoRA and full fine-tuning runs placed on its pool then train there over an encrypted, certificate-pinned connection on the home network, while datasets, checkpoints and the finished model stay on the computer that launched the run. A run trained this way gives the same weights as the same run trained locally.

- Phones as evaluation helpers (experimental, `MODELANVIL_EXPERIMENTAL_PHONE_HELPER=1`): open the page the computer serves on a phone on the home Wi-Fi, type the code from Infrastructure > Phones, and leave it charging. Evaluations queued on the phone's pool are answered in its browser and scored on the computer, with the same answers as a run on the computer. The phone works only while charging, rests when it slows from heat or its charger can't keep up, and hands a case back when unplugged.
- `scripts/two_computer_check.py`: the two-computer test for home training. Run it with helper mode on a second computer to measure wall-clock time on each, bytes sent, and whether the weights are identical.

- Experimental, off by default (`MODELANVIL_EXPERIMENTAL_KEEP_CHAT_LOADED=1`): fine-tuned (Safetensors) models stay loaded between chat replies, as GGUF models already do, instead of being copied and loaded again for each one. An idle model holds its memory for `MODELANVIL_INFERENCE_KEEP_ALIVE_SECONDS` (default 300). (334)
- Get started offers "Open labeling": label a sample campaign and export the result without setting up a model. (320)
- Search the training, evaluation and alignment histories by anything a row shows: name, model, dataset or status. (351)

- Speed you asked for, measured: when the description names a response time, the build times your model on the blind test and shows the middle value, how many answers were timed and on which computer. Missing it does not fail the model. (337)
- Saved conversations: search what was said in them, sort by title, mark favorites, and export one as Markdown. (352)
- Rate chat replies: thumbs up or down is saved with the conversation, and thumbs down still offers to send the reply to the failure inbox. Another version of a reply gets its own rating. (355)

### Fixed

- Long jobs keep their worker: loading a large model no longer lets a job's lease run out halfway, and a worker that finished a single job cleanly stays available for the next one. (348)
- Screen readers: the training presets are a group of toggle buttons under a real heading, the action column of the jobs table has a name, the improvement report's wide table can be scrolled with the keyboard, and each training-advice reason is read with its value, and the "Save as example" button is read by its visible name. (356)
- Overnight builds hold up for a whole night:
  - A connected provider can be the teacher. Builds pick it first, but every call to it was refused. Apps and agents that chat with a provider without naming a device now reach it too.
  - Replies from hosted providers that add their own fields (refusals, reasoning, empty closing chunks) are read instead of rejected.
  - The teacher and the two scored models load once per step instead of once per question. Scoring 10 cases with a 135M-parameter model loaded files 2 times instead of 20 and copied 1.3 GB instead of 13 GB. They also use the Apple GPU when they can.
  - When the computer is busy with a chat or another training run, a build waits and carries on instead of stopping. A provider that times out is asked again three times.
  - A build that is interrupted while writing or scoring keeps the examples and answers it already has, and carries on as soon as a runner starts again.
  - Every label is both trained on and tested. Labels the reviewers rarely accept get more attempts, and a build stops before training, with the counts, when a label still has too few examples. Before, a weak teacher could leave one label in the training set and the model gave that answer to everything.
  - Assistant refusals and numbered outlines no longer count as user messages.
  - Preparing the base model no longer locks the database while it copies the weights, which stopped the training service.
  - `manage.py run_local` now runs builds; before, a build started in the browser stayed at "Starting soon" unless `run_model_builds` was started by hand. A build that nothing is working on says so.
- Turning home-computer helper mode on or off no longer fails with a server error while recording it in the audit log.
- Model builds, from the first real run on a laptop: the teacher's answer is read even when split over several JSON arrays; sampled teacher calls get fresh seeds so rewrites are not word-for-word repeats; the teacher must write the user's own words, and messages that describe themselves or name their label are rewritten and kept out of the blind test; the strongest available chat model is the teacher (with a warning when it is the model being trained); the blind test scores a sorting answer only when it is the label, not a reply that mentions it, and the base model is given the job's instructions; a failed model call shows its real reason instead of "internal error".
- Loading a model for training or chat on a nearly full disk now says it needs free space (and how much) instead of "Model artifact bytes are unavailable" or "Model could not load or generate".
- Two imported-model fine-tunes finished within about a minute of each other no longer fail to publish with a duplicate model name.
- An accepted candidate counts as an improvement only on a decisive win, not on higher accuracy from a few cases.
- The replay regression gate fails when any slice regressed.
- The CPU sequence-envelope probe really saves and reloads the updated weights; re-measured, the CPU profile now admits 512 tokens per example (was 256). A missing envelope report is logged and shown in the capability ledger.

### Removed

- Learning from checked answers (GRPO), on the CPU and on worker computers. Runs made with it still open with their history and trained models. If you use a CPU alignment worker, finish or cancel its waiting runs before the update, and run `manage.py setup_cpu_rlhf_worker` again after it. (338)
- Merging adapters trained on separate computers is no longer part of the app; the code moved to `experiments/federated-adapters`. (338)

### Changed

- The privacy page lists every connection ModelAnvil can make, what it sends, who receives it and how to stop it. Settings and the API now say that a connected model you allow may also judge examples: `external_judges` in `GET /api/v1/privacy/` is true when it can happen. (339)
- Offline mode now also stops the desktop app's update check, the training runtime download, renting computers and, for an offline project, its connected tool servers. (339)
- Build plans say what will really happen. The plan names a teacher that runs outside this computer and says its provider may charge. A size, or a place to run, that the build will not use is shown beside what it will do, and needs one confirmation before the start, in the app, the API (`accept_differences`) and for agents. The size and device settings, which changed nothing, are now facts about this computer. (337)
- Replies and pulling out fields are previews: the build shows both models' answers side by side, gives no verdict and never deploys them. Sorting and checks stay fully supported. When a description does not say which job it is, the app asks. (337)
- The plan says how much evidence there is for building in the chosen language. English word checks on the teacher's messages now judge English jobs only. It also says how long a message can be: Hebrew takes almost four times the room English does. (337)
- The three example descriptions can be built exactly as written, in every app language. (337)
- The desktop app offers the training install only on Macs with Apple silicon. NVIDIA training is being tested and is not ready yet; AMD and Intel GPUs are not offered. Testers can still turn it on with `MODELANVIL_DESKTOP_TRAINING_DEVICE`, labelled untested. (337)
- The README, the sign-in screen, Get started and shared links now tell the same short story: what ModelAnvil does, what it runs on, how to start and its limits. "Nothing leaves this machine" is gone, because a connected teacher or a model download uses the network. Developer setup, the capability table and retrieval results moved to their own pages, and every public sentence has its proof on the claims page. (336)
- Release pages open with a written summary: which file to download, how to open it the first time, what is new and what the limits are. The Mac steps are correct for macOS Sequoia and later. (336)
- Three short forms for telling us that something broke, that something was confusing, or how a build went, with a code of conduct and a stated reply time. (336)
- The built-in CPU transformer trains and answers hundreds of times faster: the 4-step reference run that `setup_general_training_reference` installs went from 74 seconds to 0.2 seconds on a 4-CPU server, with the same trained weights. (333)
- Workflows: filter jobs by state with pills that show a count for each state, instead of a dropdown.
- Data Lab: each dataset version opens with a quiet panel icon at the end of its row, the same as Workflows and run history, instead of an "Inspect" button.
- Evaluate: the verdict card is a neutral card again; the verdict colour lives only in its icon tile, so a good result no longer floods the page with green.
- Calmer surfaces: icon-only row actions stay neutral until hovered, model hub staff picks use neutral borders with a secondary Download (the hub's Search stays the one primary action), and helper strips and forms (recipe plugins, context tips, pairing and server forms, recovery review) drop accent borders and tints.
- Run details: the run's properties (state, progress, worker, lease, evidence, run ID) now sit in a quiet side panel beside the report on wide screens, and in a compact two-column list on phones, instead of a card or a collapsed "Run operations" section.

- Every experimental feature is in [one list](docs/engineering/experiments.md) with its purpose, who decides about it and by when. A setting for an experiment that isn't in the list does nothing. (338)
- Design system: every corner radius, heading size and stacking level now comes from a named role, so pages share one scale and comfortable density scales corners too. Text below 12px is gone, and Fine-tune's model heading matches the other sections. (329)
- One step indicator ("Step 2 of 5" over a bar) inside pages, one layout with a properties panel for runs and model or dataset versions, file paths shown as file names with copy, every command and pasteable value on one line with a copy button, and Overview's Active work and Latest results stacked full width. (329)
- Phones: secondary sections and the properties panel fold to their heading, a form's main action stays at the bottom of the screen, and wide tables scroll sideways. (329)
- Accent colour is kept for the main action and for what is selected; decorative icons and borders are neutral. Empty lists show a picture for what they hold, runs, jobs and audit lists use a compact table, and all motion uses named durations. (329)
- Fine-tune run history is one line per run: the name over what it trained (model, method, data), then status, verdict with loss, time and steps, with Inspect and Monitor as icon buttons. Seven runs fit where five did.
- A calmer, denser look across the whole web app. The sidebar now sits on the same background as the page frame (dark only in the dark theme), and every page is one rounded sheet beside it. Headings are smaller and firmer, labels and table headers are no longer in capitals, tabs are pill filters, buttons and controls are flatter and 34px tall, and the ember colour is kept for the main action: tips and highlighted cards use neutral surfaces and decorative glows are gone.

### Security

- Releases are only made from reviewed commits on `main`, packages are built without access to any signing key, and signing waits for a person's approval. An update also has to be signed for the exact version it says it is. The update key can now be changed through a normal update. (353)
- A private way to report a security problem, with reply times and rules for safe testing: see [SECURITY.md](SECURITY.md). The page for new issues points there. (339)
- Pages run only the app's own scripts and talk only to their own server, in the desktop app and on both kinds of server. The browser keeps a connected API key in a cookie that page scripts cannot read. You stay signed in after the update, and apps and agents send their keys as before. A server behind a web server of your own should send the same headers: see [What pages may load and run](docs/engineering/page-policy.md). (404)
- Published example secrets no longer work. ModelAnvil refuses to start with one, and `docker compose up` and a local setup make their own private secrets on the first start. An existing setup keeps its saved connections: `docker compose up --build` and `make migrate` re-encrypt them. New model passports then get a new signing identity, passports made before no longer show as issued by this installation, and a checkpoint reference from an earlier run on a rented GPU has to be made again. If you start from source without `make`, run `python manage.py replace_example_secret` once. (339)

## [0.2.1] - 2026-12-09

### Changed

- Releases are fully automatic: merging a `VERSION` bump to `main` tags it, builds and signs the installers for every platform in CI, attaches the update manifest and publishes the release.
- Desktop updates are now signed with the repository's update key, so installed apps from this release on update themselves.

## [0.2.0] - 2026-12-09

The first release that installed apps can update to on their own. It turns ModelAnvil into a workspace for training small language models end to end: get data, fine-tune, evaluate, chat and deploy, on a laptop or a GPU.

### Added

- Versioning and updates: one `VERSION` file for every package, the version shown in the app's About panel with a notice when a newer release is out, `GET /api/v1/updates/` and `manage.py check_updates` on the server, `anvil version --check` in the CLI, and `vX.Y.Z` tags that build the release, attach the desktop installers and publish the update feed the desktop app reads. This changelog and an expanded contributing guide (#261).

#### Training

- Guided first run from sign-up to a first chat reply, with empty states, tips and a sample dataset (#161).
- Hyperparameter sweeps on the Training page (#171).
- Training settings recommended for each model size and hardware (#182).
- Early stopping when validation loss stops improving (#212).
- Training time and cost shown for every run (#217).
- A training report on each run, a run history that highlights the best run, and "train again" with the suggested fix (#244, #245).
- Fine-tune chat models on Macs, learning from replies only (#222).
- Train imported models of any size, from 0.5B to 8B and up, with LoRA and QLoRA (experimental) (#256).
- Learn from a bigger model while fine-tuning (distillation, experimental) (#197).
- Reinforcement learning with checked answers on SmolLM2 (experimental) (#226).
- Desktop app: one-click training runtime install and training on your GPU. The NVIDIA setup was included, but no training run on an NVIDIA card is recorded; it is being tested and is not ready yet (#211, #221).

#### Data

- Turn documents into question and answer training data (#147).
- A bigger model writes and checks training data for small models, with task templates, rare-case control and near-copy filtering (#181, #196, #203, #210).
- Stress-test models with simulated users and turn failures into training data (#184).
- Mix datasets by weight with curriculum order and leak-proof splits (#189).
- Record your app's traffic and keep the good replies as training data (#194).
- Import Hugging Face datasets into Data Lab (#195).
- Dataset health checks for contradictions, near-copies and unbalanced answers, with one-click fixes (#204, #224).
- Guardrail labels carry a one-line reason (#225).
- Save a chat reply, or a small model's miss, as a training example (#162, #207).
- Knowledge bases sync from folders and re-index changed files (#153).

#### Evaluation

- Score fine-tune comparisons with task metrics and show before and after (#187).
- Compare a small model with a big one on speed, cost and kept quality, including on your app's real questions (#188, #228).
- Regression tests that replay saved conversations against each new model version (#198).
- Evaluate and the run report answer "did training help?" (#255).
- A chat leaderboard built from blind votes (#159).

#### Models and deployment

- Model hub: Discover tab with staff picks, filtered search and hardware fit; model cards with a version picker, benchmarks and README; parallel resumable downloads; your own Hugging Face models; add any model by link (#175, #179, #183, #191, #192).
- Export GGUF at F16, Q8_0, Q6_K, Q5_K_M and Q4_K_M (#148).
- Publish fine-tuned models to Hugging Face from the app (#202).
- Deploy a trained model under a stable name in one step (#206).

#### Chat and tools

- Attach documents to a chat (#156).
- Edit a sent message and switch between versions (#158).
- Saved chat presets shared across the project (#160).
- Tokens per second and time to first token on replies (#164).
- Preview HTML and SVG code blocks in replies (#165).
- Ask before each tool call: approve, always approve or deny (#144).
- Optional, pluggable web search in research chat (#150).
- Connect remote MCP servers to chat, with OAuth sign-in (#220).
- Connect editors, agents and chat apps to local models (#146).

#### Agents and automation

- ModelAnvil as an MCP server with OAuth sign-in, so agents can drive it (#205).
- The `anvil` command line, with every MCP action available from a terminal (#257).
- A plugin system for tools, recipes, metrics and panels (#180).

#### Workspace

- Desktop app for macOS, Windows and Linux (Tauri, bundled backend, tray, installers built in CI), with signed automatic updates, smaller installers and code signing ready for certificates (#168, #227, #229, #230).
- Invite your whole team with roles, enforced on shared projects, and train on Kubernetes and Slurm clusters through compute connectors (#260).
- Live system monitor for CPU, memory, GPU memory and disk (#142).
- In-app logs, inference metrics and a job timeline (#166).
- Command palette, journey navigation and scannable tables (#186).
- Translations into Hebrew (right to left), Spanish and German (#190, #236, #237).
- Smarter-model reveal, Forge record milestones and playful empty states, all switchable in settings (#193, #216).
- Product user stories for every area (#249).
- Page gallery and Storybook built from real recorded data (#253, #259).
- HTTP API reference and a one-command local setup (#149).

### Changed

- New visual design across the web app (Forge), with two polish rounds and a pass over the training journey pages (#157, #173, #234, #235, #247).
- Faster local inference: all physical CPU cores, the chat model kept loaded with its prompt cache, metadata-only GGUF loading (about 4x faster), a GGUF engine rebuilt for the host CPU (up to 2.1x faster decode), and GGUF chat on the Apple GPU by default (#200, #201, #209, #251, #252).
- Faster decode loop: chunked streaming, throttled cancel checks, a chat state cache, fused sampling and parallel repacking (#239).
- Experimental fast CPU inference kernels, off by default behind flags (#215, #231, #232, #238, #240, #241, #242).
- Faster evaluation: each model loads once per chunk of cases, and cases decode together through parallel slots (#208, #213).
- Faster polled API lists and Evaluations page polling (#151).
- Backend tests run in parallel; lint and Node 24 checks added (#154).
- CI runs on push only for `main` (#141).
- Relicensed under the Apache License 2.0 (#254).

### Fixed

- Keyboard focus is kept, replies are announced once, and contrast meets the accessibility checks (#176, #218).
- Phone layouts no longer overflow on Fine-tune, Data Lab and Evaluate (#235).
- The isolated evaluation image uses the Node.js build for its own architecture (#140).

### Security

- Fixed role escalation and account takeover in the organization API (#143).
- Project-restricted API keys stay inside their project, and client storage keys are namespaced (#155).
- The dev stack stays on localhost, reset codes are hidden, and npm advisories are cleared (#170).
- The live endpoint health check requires the engineer role (#178).
- Process-wide logs are shown only to platform staff when several workspaces exist (#243).
- Hardening: compute plugin IDs can't be module paths, GGUF validation stays structural, the extension host allowlist is exact match, transfer parts reject bad sizes and digests, restore rehearsal doesn't follow symlinks, and backups omit API-key material (#113, #114, #115, #118, #119, #120, #121).
- Pinned opentelemetry-api 1.45.2 and redacted a legacy owner address (#136, #137).

## [0.1.0] - 2026-11-13

The first installable self-host release.

### Added

- Project workspace with datasets, training, evaluation and releases, and a sidebar ordered around the local workflow (#7, #11, #14, #15, #80).
- Dataset Bank of licensed open datasets with verified, resumable downloads (#2, #4, #5, #10, #28).
- Document import with resumable OCR, typed review decisions and durable data recipes (#8, #35, #50, #56).
- Local training on CPU and Apple GPU: full fine-tuning and LoRA, continued pretraining on weighted corpora, DPO, reward models, RLOO and GRPO (#7, #49, #51, #53, #60, #61, #62, #69).
- Vision-language LoRA training with image chat, and CPU speech training and generation (#63, #64).
- Durable evaluation with preserved source identities, blind preference review and reviewed releases (#11, #25, #57).
- Retrieval and Context Lab: token-aware chunking, pinned local embeddings, PostgreSQL exact, HNSW and full-text search, and measured local RAG answers with verified citations (#30, #31, #36, #38, #40, #41, #43, #44, #45, #46).
- Local inference: compatible chat API, GGUF on CPU, Apple and Vulkan backends, and comparison with approved providers (#48, #52, #54, #55, #59, #138).
- Native tool chat with scoped MCP and an isolated Python sandbox (#65).
- Document research with current-source citations (#67).
- Weight exports with real Q8 quantization (#58).
- Runpod GPU provisioning and custom compute and task plugins (#9).
- Private team reviewer invitations with immediate revocation (#34).
- Offline CPU self-host package with an install, upgrade, backup and restore controller (#66, #122, #125, #128, #133, #134).
- Hardened production packaging (#12).
- Accelerator readiness per operation (#68).
- `make premerge`, pinned Node.js 24 and a CPU golden-path CI job (#74, #77, #86).
- ModelAnvil brand assets and logo (#1, #3, #6).

### Security

- Project privacy policy, safe diagnostics and current access checks (#23).
- Upgraded vulnerable Python runtimes and replaced a vulnerable cache dependency (#19, #48, #87).
- Paid providers stay off by default; insecure development defaults are refused (#72, #75).
- Hardened API contracts: schema version windows, worker artifact grants, tool sandbox and executor payloads, pagination cursors, artifact tombstones, idempotent replay, request ids, tenancy resets, secret redaction in logs and the CLI, and job visibility (#91 to #112).

[Unreleased]: https://github.com/nirtuttnauer/ModelAnvil/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/nirtuttnauer/ModelAnvil/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/nirtuttnauer/ModelAnvil/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/nirtuttnauer/ModelAnvil/releases/tag/v0.1.0
