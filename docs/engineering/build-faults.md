# What a model build does when something breaks

Every step of a build is run against every fault below, in a process of its own with a real database, the real API, a
real dataset upload and models that answer over HTTP. Training and deploying are stand-ins, so this shows that a build
carries on, not that a model learns.

Run one case, a whole fault, or everything (about a minute and a half on four cores):

```
python manage.py test modelanvil.builds.test_faults -k train_disk_full
python manage.py test modelanvil.builds.test_faults.KillTests
python manage.py test modelanvil.builds.test_faults --parallel auto
```

After every case the build is finished, with the same number of examples, one training run, one deployment and the same
blind test as a build that nothing happened to.

| Step | Process killed | Network down | Disk full | Disk nearly full | Asleep for 4 days | Clock set back 5 h |
| --- | --- | --- | --- | --- | --- | --- |
| `test` | goes on | stops, says why | goes on | waits for room | goes on | goes on |
| `approve` | goes on | not used | goes on | goes on | goes on | goes on |
| `write` | goes on | stops, says why | goes on | waits for room | goes on | goes on |
| `train` | goes on | not used | goes on | waits for room | goes on | goes on |
| `evaluate` | goes on | stops, says why | goes on | waits for room | goes on | goes on |
| `package` | goes on | not used | goes on | goes on | goes on | goes on |
| `deploy` | goes on | not used | goes on | goes on | goes on | goes on |

- **goes on**: nobody has to do anything. After a killed process or a disk where nothing can be written, the next try can
  take up to ten minutes: that is how long a runner's claim on a build lasts.
- **waits for room**: the build says that it waits for disk space and goes on by itself when there is some.
- **stops, says why**: a connected model did not answer four times within about a minute and a half. "Carry on from here"
  continues with the examples and answers that are there. Models on this computer need no network.
- **not used**: nothing in this step leaves the computer, so the network makes no difference. The case still runs.

Faults come in the middle of a step that asks models questions. In the other steps a full disk refuses the first thing
they write, and every other fault comes after their work and before it is saved.

Not covered here: training itself, which runs in its own service and carries on from its last checkpoint, and power
loss, where the file system decides what the last seconds before it look like.
