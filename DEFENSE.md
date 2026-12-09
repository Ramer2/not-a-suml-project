# Task 3: Containerize the Iris app with Docker (defense notes)

The flow: **Dockerfile → `docker build` → image → `docker run` → container → app at http://localhost:8501.**

The Task 2 notes about the app code itself are in git history: `git show 97cce4e:DEFENSE.md`.

This file covers three tasks: Task 3 (Docker) comes first,
[Task 4 (GitHub Actions)](#task-4-automate-tests-and-docker-builds-with-github-actions-defense-notes) follows, and
[Task 5 (MLflow)](#task-5-experiment-tracking-and-model-versioning-with-mlflow-defense-notes) is last.

---

## 1. Project structure

```
not-a-suml-project/     project root = build context (run docker build from HERE)
├── Dockerfile          NEW: instructions for building the image
├── .dockerignore       NEW: what Docker leaves out of the build context
├── requirements.txt    NEW: Python packages with pinned versions
├── model.joblib        trained model from Task 1 (copied INTO the image)
├── train_model.py      Task 1 script (NOT in the image)
└── app/
    ├── predict.py      unchanged from Task 2
    └── app.py          unchanged from Task 2
```

| File | Job |
|---|---|
| `Dockerfile` | Recipe for the image: base Python, install packages, copy app + model, start command. |
| `requirements.txt` | Which packages `pip` installs in the image, each with an exact version (`==`). |
| `.dockerignore` | Files Docker should not send to the build (venv, caches, IDE files, training script). |

**What ends up inside the image** (checked with `docker run --rm iris-streamlit ls -la /app /app/app`):

```
/app/
├── requirements.txt
├── model.joblib
└── app/
    ├── app.py
    └── predict.py
```

The image has no training script, no dataset and no venv, only what the running app needs.

---

## 2. Walking through the files

### `Dockerfile`, line by line

```dockerfile
FROM python:3.12-slim
```
Starts from an existing image that already has Python 3.12 installed. The app ran on Python 3.12 in
Task 2, and scikit-learn 1.9.1 (the version that saved the model) installs on it.
`docker run --rm iris-streamlit python --version` prints `Python 3.12.x`. `slim` leaves out extra OS
packages, so the image is smaller. It does **not** include Streamlit or scikit-learn; we install those below.

```dockerfile
WORKDIR /app
```
Sets the working folder inside the image. From now on, `.` means `/app`.

```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
```
Copies `requirements.txt` from my computer to `/app/requirements.txt` in the image, then installs the
packages. `RUN` happens **at build time**, so the packages become part of the image.
`--no-cache-dir` tells pip not to keep its download cache, which makes the image smaller.

```dockerfile
COPY app/ ./app/
COPY model.joblib .
```
Code goes to `/app/app/`, model to `/app/model.joblib`.

```dockerfile
EXPOSE 8501
```
Documents that the app listens on port 8501. It does **not** open the port to my computer on its own;
that is what `-p` in `docker run` does.

```dockerfile
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```
The command that runs **when a container starts** (not during the build). The list form
`["program", "arg1", ...]` is what the assignment asks for.
`--server.address=0.0.0.0` makes Streamlit listen on all of the container's network interfaces
(explained in section 3).

**Why copy `requirements.txt` before the code?** Docker caches every step. If I change `app.py` and
rebuild, Docker reuses the cached `pip install` and only repeats the `COPY` steps after it. If the code were
copied first, every code change would reinstall all packages.

### Why `predict.py` did not need any change

```python
MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"
```
Inside the container: `__file__` = `/app/app/predict.py` → `.parent` = `/app/app` → `.parent` = `/app`
→ `/app/model.joblib`. That is exactly where `COPY model.joblib .` puts it. The path is built from the
file's location, not from the folder the program was started in, so it works on my computer and in
the container without changes.

### `requirements.txt`

```
streamlit==1.67.0
scikit-learn==1.9.1
joblib==1.6.0
```
- These are the three packages the code imports.
- `scikit-learn==1.9.1` comes from the model file: `model.joblib` stores the version that saved it
  (`_sklearn_version` = `1.9.1`). Loading a model with a different scikit-learn version gives an
  `InconsistentVersionWarning` and can break or give wrong results.
- numpy, scipy, pandas and others get installed automatically as dependencies of these three. They are
  not pinned. The assignment says a short requirements.txt does not lock every indirect dependency,
  and that is fine for this exercise.

### `.dockerignore`

```
.venv/
venv/
**/__pycache__/
**/*.pyc
.pytest_cache/
.idea/
.git/
train_model.py
tests/
.github/
*.md
```
Before building, Docker sends the build context (the whole folder) to the builder. `.dockerignore`
removes files from it:
- `.venv/`, `venv/`: my local virtual environment. It can be hundreds of MB, it was made for my own
  computer, and the image installs its own packages anyway.
- `**/__pycache__/`, `**/*.pyc`: Python cache, recreated automatically. The `**/` means "in any folder".
  A plain `__pycache__/` only matches a folder in the project root. Running the app locally creates
  `app/__pycache__/`, and without `**/` that folder would be copied into the image by `COPY app/ ./app/`.
  I tested both versions.
- `.pytest_cache/`: the cache that pytest creates when I run the Task 4 test locally. The app does not
  need it.
- `.idea/`: PyCharm project settings that are still in the repo. `.git/`: git history.
- `train_model.py`: the container needs the **trained model**, not training.
- `tests/`, `.github/`: the Task 4 test and CI workflow. GitHub runs them; the container does not need them.
- `*.md`: these notes.

What it keeps: `app/`, `model.joblib`, `requirements.txt`, i.e. everything `COPY` needs.
If I added `model.joblib` to `.dockerignore`, the build would fail at `COPY model.joblib .` because the file would not be found.

There is no `.vscode/` line because the project has no such folder. Even if VS Code created one, it could
not get into the image: `COPY` only takes `requirements.txt`, `app/` and `model.joblib`.

---

## 3. Questions from the assignment

### The four you must be ready to explain

**Q1. What is the difference between an image and a container?**
- **Image** = the result of `docker build`. A packaged, read-only template: Python, the packages, the
  code and the model. It does not run.
- **Container** = a running instance created from an image by `docker run`.

It works like a class and an object: one image, as many containers as you want. Stopping or removing a
container does not delete the image. `docker images` lists images; `docker ps` lists running containers.

**Q2. What does the final `.` in `docker build -t iris-streamlit .` mean?**
It is the **build context**: the folder Docker can take files from. `COPY` source paths are relative to
it (the destination paths are relative to `WORKDIR`), and Docker looks for the `Dockerfile` there. That is
why I run the command from the project root. From another folder, Docker would not find the `Dockerfile`,
or `COPY model.joblib .` would fail.
`-t iris-streamlit` gives the image its name.

**Q3. Why must `model.joblib` be inside the image?**
A container sees only its own filesystem, the files that are in the image. It cannot see the files on
my computer. `predict.py` loads `/app/model.joblib` when the app starts. If `model.joblib` is missing from
the project folder, `docker build` fails at `COPY model.joblib .`. If the Dockerfile had no
`COPY model.joblib .` line at all, the image would build, but the app would fail with a
`FileNotFoundError` as soon as the page loads.
It also makes the image self-contained: the same image works on any computer with Docker, and
it ships **the exact model I evaluated** in Task 1 (accuracy 0.9333). The container does not retrain.

**Q4. What does `-p 8501:8501` do?**
It publishes a port: `-p HOST_PORT:CONTAINER_PORT`. A container has its own network, so without `-p`,
`localhost:8501` on my computer does not reach it. `-p 8501:8501` maps port 8501 on my computer to port
8501 in the container, where Streamlit listens, so the browser can use `localhost:8501`:

```
browser → localhost:8501 (my computer) → port 8501 (container) → Streamlit
```

If port 8501 were busy on my computer, `-p 8502:8501` would work with `localhost:8502`. The checkpoint
requires `8501:8501`, though.

### Other questions from the learning material (short answers)

**Why `--server.address=0.0.0.0`?**
Inside a container, `localhost` is the container's own loopback. Traffic forwarded by `-p` arrives on the
container's network interface, not on its loopback. If Streamlit listened only on `localhost`, the
browser could not connect even with `-p`. `0.0.0.0` = listen on all interfaces.

**Does the image contain an operating system?**
It contains Linux system files and programs (the `python:3.12-slim` base), but no kernel of its own.
Containers use the host's kernel. On Linux that is my computer's own kernel. On Windows and macOS,
Docker Desktop runs a small Linux VM (WSL 2 on Windows), and the containers use that VM's kernel.

**Build time vs run time?**

| Stage | Example | What happens |
|---|---|---|
| Build time | `RUN pip install -r requirements.txt` | Installs packages into the image. |
| Build time | `COPY model.joblib .` | Adds the model to the image. |
| Run time | `CMD ["streamlit", ...]` | Starts the app when a container starts. |
| Run time | `docker run -p 8501:8501 iris-streamlit` | Creates the container and publishes the port. |

**I changed `app.py`. Why don't I see the change?**
The image is a snapshot taken at build time. Run `docker build` again, then start a new container.

**The build took a few seconds and says `Using cache` (or `CACHED`). Did it really build anything?**
Yes. Docker reuses every step whose inputs have not changed since the last build, so `pip install` does
not run again. To show a build from scratch: `docker build --no-cache -t iris-streamlit .`. It downloads
all packages again, so it needs internet and takes longer.

**Why pin versions with `==`?**
Without a version, a build next month could install a newer release, and the same Dockerfile would
give a different environment. `==` fixes the versions of these three packages, so later builds change
much less. It doesn't lock everything: indirect dependencies and the `python:3.12-slim` base image can
still change. For scikit-learn the pin matters most, because the model must be loaded with a compatible version.

**What does the warning `Running pip as the 'root' user` during the build mean?**
It warns that installing as root can conflict with the system's own Python packages. In a container
that does not matter: the container is isolated and nothing else uses its Python. The build still succeeds.
(It only shows when the `pip install` step actually runs, not when it comes from the cache.)

**The build starts with `DEPRECATED: The legacy builder is deprecated`. Is that a problem?**
No. Ubuntu's `docker.io` package comes without the `buildx` plugin, so Docker uses its older builder.
The image is still built correctly; the output ends with `Successfully tagged iris-streamlit:latest`.

**Streamlit prints a Local, a Network and an External URL. Which one do I open?**
`http://localhost:8501`, the Local URL. Streamlit prints these addresses from inside the container, so it
does not know about `-p`. The Local URL is right only because I mapped 8501 to 8501; with `-p 8502:8501`
it would still say 8501, but the browser would need `localhost:8502`. The Network URL (`172.17.x.x`) is
the container's address on Docker's internal network, and the External URL is Streamlit's guess at my
public IP. The browser reaches the app through the `-p` mapping, so `localhost` is the address to use.

**Something fails. Where do I look?**
- **`docker build` says `'docker build' requires 1 argument`** → the build context is missing.
  Add the final `.`: `docker build -t iris-streamlit .` (see Q2).
- **The image does not build** → find the first failed step in the output. Did I run the command from
  the project root? Did `.dockerignore` hide a file that `COPY` needs?
- **It builds, but the container stops** → read the error from `docker run`: check the `CMD` command,
  the script path, the installed packages.
- **`docker run` says `port is already allocated` or `address already in use`** → something already uses
  port 8501: an old container (`docker ps`, then `docker stop <CONTAINER ID>`) or a local
  `streamlit run` left over from Task 2 (stop it with Ctrl+C).
- **The page opens, but prediction fails** → is `model.joblib` at `/app/model.joblib`? Are the package
  versions compatible with the model? Quick check:
  `docker run --rm iris-streamlit python app/predict.py` should print `predict.py OK`.
- **The container runs, but the browser cannot connect** → Streamlit on port 8501 and address `0.0.0.0`?
  Did I use `-p 8501:8501`?

---

## 4. Demo script (what to show in class, in VS Code)

Before class:
- Make sure Docker is running. On this laptop the Docker service starts with the system, and `docker info`
  checks it. Section 5 of the Task 4 part lists the two errors it can print and how to fix them.
- In VS Code: **File → Open Folder…** and choose `not-a-suml-project` (the folder with the `Dockerfile`).
- Open a terminal: **Terminal → New Terminal** (Ctrl+`). It starts in the project root; `ls` should list
  `Dockerfile`, `app` and `model.joblib`.

You don't need the venv for this task. Python and the packages live in the image.

1. Prove Docker works:
   ```
   docker --version
   docker info
   ```
2. Show the files in the VS Code Explorer: `Dockerfile`, `.dockerignore`, `requirements.txt` (section 2).
3. Build the image:
   ```
   docker build -t iris-streamlit .
   ```
   Success = no errors, and the output ends with `Successfully tagged iris-streamlit:latest`. Then:
   ```
   docker images
   ```
   lists `iris-streamlit`.
4. Run a container:
   ```
   docker run -p 8501:8501 iris-streamlit
   ```
   The terminal now shows Streamlit's log and stays busy while the container runs.
   Optional: open a second terminal with the **+** in the terminal panel (Ctrl+Shift+`) and run
   `docker ps`. It shows the container with `0.0.0.0:8501->8501/tcp`.
5. Open http://localhost:8501 (Ctrl+click the Local URL in the terminal, or type it in the browser).
   Check that all four inputs are on the page. Then test all three flowers, clicking **Predict** after
   each change:

| Sepal L | Sepal W | Petal L | Petal W | Expected |
|---|---|---|---|---|
| 5.1 | 3.5 | 1.4 | 0.2 | Setosa |
| 7.0 | 3.2 | 4.7 | 1.4 | Versicolor |
| 6.3 | 3.3 | 6.0 | 2.5 | Virginica |

6. Click into the terminal where `docker run` is running and press **Ctrl+C**. Streamlit prints
   `Stopping...` and the container stops. Then:
   ```
   docker ps -a
   docker images
   ```
   `docker ps -a` lists the container as `Exited`: it is stopped, not deleted. `docker images` still
   lists `iris-streamlit`: stopping a container does not delete its image.

If asked to prove the model and the code are inside the image:
```
docker run --rm iris-streamlit python app/predict.py
docker run --rm iris-streamlit ls -la /app /app/app
```
The first prints `predict.py OK`, the second lists the files from section 1. `--rm` deletes the
container as soon as the command finishes.

---
---

# Task 4: Automate tests and Docker builds with GitHub Actions (defense notes)

The flow: **`git push` → GitHub starts the workflow → check out the code → install Python and the
packages → `pytest` → `docker build` → log in to GHCR → `docker push` → `ghcr.io/ramer2/iris-streamlit:latest`.**

---

## 1. New files

```
not-a-suml-project/
├── .github/
│   └── workflows/
│       └── ci.yml        NEW: the GitHub Actions workflow
├── tests/
│   └── test_app.py       NEW: one pytest test for predict()
├── .gitignore            NEW: keeps .venv, __pycache__ and .pytest_cache out of git
├── Dockerfile            unchanged from Task 3
├── .dockerignore         lines added: .pytest_cache/, tests/, .github/
├── requirements.txt      unchanged from Task 3
├── model.joblib          unchanged (it must be committed: the runner only gets what is in git)
└── app/                  unchanged
```

| File | Job |
|---|---|
| `tests/test_app.py` | Calls `predict()` with one flower and checks that the answer is one of the three species. |
| `.github/workflows/ci.yml` | Tells GitHub what to do on every push: test, build, log in, push the image. |
| `.gitignore` | Stops git from committing the local venv and the cache folders that Python and pytest create. |

The tests and the workflow do not go into the image: the `Dockerfile` copies only `requirements.txt`,
`app/` and `model.joblib`.

---

## 2. Walking through the files

### `tests/test_app.py`

```python
from app.predict import predict
```
Imports the function from `app/predict.py`: `app` is the folder, `predict` is the file in it.
This works when the tests run as `python -m pytest` from the project root, because `python -m` puts the
current folder on Python's import path, and Python finds the `app/` folder there.
Plain `pytest` does not add the current folder and fails with
`ModuleNotFoundError: No module named 'app'`. I tried both. The assignment and the workflow both use
`python -m pytest`.

`app/` has no `__init__.py`. Python 3 still imports it as a package (a "namespace package").

Importing `app/predict.py` also runs its top-level code, so the import already loads `model.joblib`.
If the model file were missing or could not be loaded, the test would fail at this line.

```python
def test_prediction_returns_valid_species():
```
pytest looks for files named `test_*.py` and runs every function in them whose name starts with `test_`.

```python
    features = [5.1, 3.5, 1.4, 0.2]
    result = predict(features)
    assert isinstance(result, str)
    assert result in {"setosa", "versicolor", "virginica"}
```
- Four valid measurements in training order (a setosa flower from the dataset).
- `predict()` from Task 2 returns the species **name** (`SPECIES[label]`), not the class ID 0/1/2.
  The assignment says to test the function's real contract, so the test checks for a string and the
  three names. I did not change `predict()` to fit the `{0, 1, 2}` example in the PDF.
- If an `assert` condition is false, pytest marks the test as failed and prints the values it compared.

What the test does **not** prove: that the predicted species is the right one, or how accurate the model
is. It proves that the model loads and returns an allowed class. The accuracy (0.9333) was measured in Task 1.

### `.github/workflows/ci.yml`, line by line

```yaml
name: Iris CI
```
The name shown in the Actions tab.

```yaml
on:
  push:
```
The **event**: GitHub starts the workflow on every push, to any branch.

```yaml
jobs:
  test-and-build:
    runs-on: ubuntu-latest
```
One **job** called `test-and-build`. It runs on a fresh Ubuntu machine from GitHub, called a **runner**.

```yaml
    permissions:
      contents: read
      packages: write
```
What the job's `GITHUB_TOKEN` may do. `contents: read` lets the checkout step read the repo.
`packages: write` lets the job push to GitHub Packages, and GHCR is part of GitHub Packages.
Without `packages: write`, the push step fails with a permission error.

```yaml
    env:
      IMAGE: ghcr.io/ramer2/iris-streamlit:latest
```
The image name. It is defined once, and the build and push steps use it as `$IMAGE`.
- `ghcr.io` is the registry.
- `ramer2` is the owner of the repository. The repo is `Ramer2/not-a-suml-project`, but Docker only accepts
  lowercase image names: `ghcr.io/Ramer2/...` fails with
  `repository name (Ramer2/iris-streamlit) must be lowercase`. I checked this.
- `iris-streamlit` is the image name from Task 3.
- `latest` is the tag.

```yaml
      - name: Check out the repository
        uses: actions/checkout@v7
```
The runner starts without the project files. This step downloads the repo at the commit that was pushed.
`uses:` runs a ready-made action, and `@v7` is its version.

```yaml
      - name: Set up Python
        uses: actions/setup-python@v7
        with:
          python-version: "3.12"
```
Installs Python 3.12, the same version as in the Docker image. The quotes make YAML read it as text
(without them, `3.10` would turn into the number `3.1`).

```yaml
      - name: Install dependencies
        run: pip install -r requirements.txt pytest==9.2.0
```
`run:` runs a shell command. This installs the app's packages plus pytest, pinned with `==` like the rest.
pytest is not in `requirements.txt` on purpose: the Docker image installs that file, and the running
app does not need pytest. The assignment allows a pinned test dependency in the workflow instead.

```yaml
      - name: Run tests
        run: python -m pytest
```
Runs the test. If it fails, the command ends with an error code, the step turns red and **all later
steps are skipped**, so nothing gets built or published.

```yaml
      - name: Build Docker image
        run: docker build -t "$IMAGE" .
```
The same command as in Task 3, only the name is the full GHCR address. GitHub's Ubuntu runners
come with Docker installed. The build uses the committed `Dockerfile`, `requirements.txt`, `app/` and `model.joblib`.

```yaml
      - name: Log in to GHCR
        uses: docker/login-action@v4
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
```
Logs Docker in to `ghcr.io`. `github.actor` is the account that pushed. `secrets.GITHUB_TOKEN` is a
temporary token that GitHub creates for each job, with the rights from the `permissions:` block.
It expires when the job ends. No password or personal token is written in the file.
`${{ ... }}` is a GitHub expression: GitHub fills in the value before the step runs.

```yaml
      - name: Push image to GHCR
        run: docker push "$IMAGE"
```
Uploads the image to the registry. After a green run it is at `ghcr.io/ramer2/iris-streamlit:latest`.

**Why one job and not two?** The steps of one job run in order on one machine, and a failed step stops
the rest. That gives the order "test → build → publish" with no extra setup. Two jobs would run on two
separate machines, so the publish job would need `needs:` and would not have the built image.

### `.gitignore`

```
.venv/
__pycache__/
.pytest_cache/
```
The local venv is in `.venv/`, and running the tests creates `.pytest_cache/` and `__pycache__/` folders.
They belong to my computer only, so git ignores them. In `.gitignore` a pattern without a `/` at the
start matches in every folder. `.dockerignore` works differently, which is why Task 3 needed `**/` there.

---

## 3. Questions from the assignment

### The four you must be ready to explain

**Q1. What starts the workflow?**
A push to the repository, to any branch (`on: push`). GitHub reads the files in `.github/workflows/`
and starts each workflow whose event matches. Each run uses the code from that push. The push that
added `ci.yml` started the first run.

**Q2. What does the test check?**
It checks that `predict()` can be imported (which also loads `model.joblib`), accepts four measurements
and returns a string that is one of the three species names. It does not check that the species is
correct, and it does not measure accuracy.

**Q3. Why does testing come before publishing?**
So a version that fails the test or the Docker build is not published. The test is basic: a
`predict()` that always returned `"setosa"` would still pass it. If the test fails, the job stops and GitHub skips the
build, login and push steps. GHCR keeps the last good image. The Docker build is a second, separate
check: a passing test does not prove that the image builds (for example, a typo in the `Dockerfile`,
or `.dockerignore` hiding `model.joblib`). The push runs only after both checks pass.

**Q4. How does the workflow get permission to push the image?**
GitHub creates a temporary `GITHUB_TOKEN` for every job. The `permissions:` block sets what it may do:
`contents: read` and `packages: write`. The login step gives this token to `ghcr.io` as the password,
with `github.actor` as the username, and `docker push` then uses that login. The file contains no
password or personal token; the token comes from `secrets.GITHUB_TOKEN` and expires when the job ends.

### Other questions from the learning material (short answers)

**Where do the commands run?**
On a runner: a fresh virtual machine (`ubuntu-latest`) from GitHub. GitHub preinstalls common tools on
it, such as git and Docker, but it has no project files, none of the project's packages, not my venv and
not my local Docker image. That is why the workflow checks out the code and installs the packages. Each run is a fresh attempt to rebuild the project from what is committed.

**Does my local Docker image go to GitHub when I push?**
No. A push sends only committed files, and the runner builds a new image from them. If the build
fails on GitHub but works on my computer, I check what is in the repo (`git ls-files`), not what is on
my disk. That is also why `model.joblib` must be committed.

**What does a green run prove?**
That the test passed, the image built and the push succeeded. It does not prove that someone opened
the Streamlit page and tried the inputs; I did that browser check in Task 3.

**Is the app online now?**
No. GHCR stores images so people can find and download them (`docker pull`). It does not run them.
To use the app, someone must `docker run` the image.

**`latest` or a version tag?**
`latest` is a label that moves: every green run replaces it with the new image. A tag with the commit
SHA names the commit that the image was built from, so it is easy to find the build for one commit.
Tags can still be overwritten; only the image digest (`sha256:...`) identifies the exact image content.
The checkpoint asks for `latest`, so the workflow publishes only that. A SHA tag would need one more `docker tag` and `docker push` with `$GITHUB_SHA` in the name.

**Does every push publish a new image?**
Yes. A push to any branch runs the whole workflow, and a green run replaces `latest`. The assignment
asks for a run on every push. To publish only from `master`, the login and push steps would get
`if: github.ref == 'refs/heads/master'`.

**Why is the image under `ramer2` and not under my account?**
The `IMAGE` line in `ci.yml` names `ramer2`, the account that owns the repository
`Ramer2/not-a-suml-project`. So the image goes to `ghcr.io/ramer2/...`, no matter which of us pushed.

**Who can see the image?**
Everyone. Our package is **public**: its GitHub page opens without signing in, and `docker pull` works
without `docker login`. I checked both. Because the workflow pushed it with `GITHUB_TOKEN`, GitHub linked
the package to the repository, so it shows in the repo's **Packages** sidebar.
The GitHub docs say a new package starts as private, but ours was public right after the first push.
If a package were private, `docker pull` would first need `docker login ghcr.io` with a personal access
token (classic, `read:packages`).

**Why `python -m pytest` and not just `pytest`?**
See the import explanation in section 2. In short: `python -m` adds the project root to the import path,
plain `pytest` does not, and then `from app.predict import predict` fails.

**A step failed. Where do I look?**
Open the red run in the Actions tab, click the job and read the first error in the red step.

| Failed step | Check first |
|---|---|
| Install dependencies | Package names, pinned versions, Python version. |
| Run tests | `python -m pytest` (not `pytest`), the model path, the assertion, is `model.joblib` committed? |
| Build Docker image | `Dockerfile` paths, `.dockerignore`, are all the files the build needs committed? |
| Log in to GHCR / Push image to GHCR | `packages: write`, lowercase image name, the package settings on GitHub. |

If an `iris-streamlit` package already existed and was pushed by hand (not by this workflow), the
`GITHUB_TOKEN` may not be allowed to write to it. Fix it on the package page under **Package settings** →
**Manage Actions access**: add this repository with the **Write** role.

**Our first run was red: `error from registry: denied` in "Push image to GHCR".**
Install, test, build and login passed. The push uploaded all the layers, and then the registry refused to
save the `latest` tag. That same push had just created the package. I changed no file and re-ran the failed
job (Actions tab → the run → **Re-run jobs** → **Re-run failed jobs**, or
`gh run rerun <run id> --failed`), and the re-run was green. The most likely reason: the package did not
exist before, and GitHub set up the repository's write access to it while the first push was still running.

**The push of `ci.yml` is rejected with `refusing to allow an OAuth App to create or update workflow ... without workflow scope`.**
GitHub needs a login with the `workflow` scope to accept files in `.github/workflows/`. Run
`gh auth refresh -s workflow`, then push again. My `MarcinGolbergUni` login already has this scope.

---

## 4. Demo script (what to show in class)

Before class:
- In VS Code, open `not-a-suml-project` and open a terminal in the project root.
- On GitHub, check that the run for the latest commit is green (Actions tab).

1. Run the test locally:
   ```
   source .venv/bin/activate
   python -m pytest
   ```
   The output ends with `1 passed`. `python -m pytest -v` also prints the test's name.
   If `.venv` does not exist, create it first (any Python 3.12 works; this uses `uv`):
   ```
   uv venv --python 3.12 .venv
   source .venv/bin/activate
   uv pip install -r requirements.txt pytest==9.2.0
   ```
2. Show `tests/test_app.py` and `.github/workflows/ci.yml` in the Explorer (section 2).
3. On GitHub, open the repo's **Actions** tab and click the latest **Iris CI** run (green check). Click the
   `test-and-build` job and expand:
   - **Run tests**: shows `1 passed`.
   - **Push image to GHCR**: ends with `latest: digest: sha256:...`, which proves the image was uploaded.
4. Show the image: on the repo's main page, the right sidebar has **Packages** → `iris-streamlit`. The
   direct link is https://github.com/users/Ramer2/packages/container/package/iris-streamlit. The page shows
   `ghcr.io/ramer2/iris-streamlit:latest` and the `docker pull` command.
5. Optional, to show that a push starts a run: change something small (for example, a line in this file),
   commit it and push it. The Actions tab shows a new run with a yellow dot while it runs, then a green check.
6. Run the published image from the terminal (details in section 5):
   ```
   docker pull ghcr.io/ramer2/iris-streamlit:latest
   docker run -p 8501:8501 ghcr.io/ramer2/iris-streamlit:latest
   ```
   Open http://localhost:8501, test a flower, then press Ctrl+C. This shows that the image in GHCR is the
   working app.

---

## 5. How to run the image from the terminal (this machine)

I tested every command below on this laptop, in a normal terminal, without `docker login`.

**Check that Docker works:**
```
docker info
```
It prints details about the Docker server. On this machine Docker starts with the system, and my user is
in the `docker` group, so no `sudo` is needed. Two errors can show up instead:
- `Cannot connect to the Docker daemon` → Docker is not running. Start it with `sudo systemctl start docker`.
- `permission denied ... docker.sock` → the user is not in the `docker` group. Use `sudo docker ...`, or run
  `sudo usermod -aG docker $USER` and then log out and in again.

**Run the published image (Task 4):**
```
docker pull ghcr.io/ramer2/iris-streamlit:latest
docker run -p 8501:8501 ghcr.io/ramer2/iris-streamlit:latest
```
`docker pull` downloads the image that the workflow pushed. The package is public, so no login is needed.
The first time it ends with `Status: Downloaded newer image for ghcr.io/ramer2/iris-streamlit:latest`, and
later with `Status: Image is up to date ...` if nothing changed.
`docker run` works the same as in Task 3; only the image name is different. Open http://localhost:8501,
test the three flowers from the table in section 4 of Task 3, then stop the container with **Ctrl+C**.

Why `docker pull` first? `docker run` downloads a missing image by itself, but it does not update an image
that is already on the machine. `docker pull` gets the newest `latest` from GHCR.

**Quick check without a browser:**
```
docker run --rm ghcr.io/ramer2/iris-streamlit:latest python app/predict.py
```
It prints `predict.py OK`: the code and the model inside the published image work.

**Build the image from the repo instead (Task 3):**
```
docker build -t iris-streamlit .
docker run -p 8501:8501 iris-streamlit
```
Run these from the project root. Both images contain the same app. The difference is where the image was
built: `iris-streamlit` on my machine, `ghcr.io/ramer2/iris-streamlit` on GitHub's runner.

If `docker run` says `port is already allocated`, something already uses port 8501. See "Something fails.
Where do I look?" in the Task 3 part.

---

# Task 5: Experiment tracking and model versioning with MLflow (defense notes)

The flow: **`train_model.py` → 4 runs in `iris-model-zoo` → pick the best F1-macro → `app/model.joblib` + `app/model_meta.json` → register as `IrisModel` → Streamlit shows the metadata.**

## 1. How to run it

```
# once: Python 3.12 venv with the training packages
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-train.txt

# terminal 1, project root: tracking server (keep it running)
.venv/Scripts/mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000

# terminal 2, project root
.venv/Scripts/python train_model.py
.venv/Scripts/streamlit run app/app.py
```

The system Python on this machine is 3.10, and the pinned `streamlit==1.67.0` and
`scikit-learn==1.9.1` do not install on it. The Docker image uses 3.12, so the venv does too.

## 2. What changed

| File | Change |
|---|---|
| `train_model.py` | Rewritten. Trains 4 models with MLflow tracking, then saves and registers the best one. |
| `app/model.joblib` | New location of the model (was `model.joblib` in the root, now deleted). Written by the script. |
| `app/model_meta.json` | New. Name, metrics and run ID of the winner, plus the project version. |
| `app/app.py` | Footer that reads `model_meta.json`: version, best model, run ID, accuracy, MLflow link. |
| `app/predict.py` | Loads `app/model.joblib` instead of the root file. |
| `requirements-train.txt` | New: `requirements.txt` plus pinned `mlflow==3.18.1` and `matplotlib==3.11.2`. |
| `Dockerfile` | No longer copies the root `model.joblib`. The model now comes in with `app/`. |
| `.gitignore`, `.dockerignore` | Leave out `mlflow.db` and `mlartifacts/` (the local tracking store). |

MLflow lives in a separate requirements file because only training needs it. The app and the Docker
image still install `requirements.txt` alone, so the image and the CI job do not grow by the size of MLflow.

## 3. Decisions in `train_model.py`

- **Same split for all four models.** One `train_test_split(test_size=0.20, random_state=67)`, the
  same split as Task 1. Every metric logged for comparison comes from this 20% **validation** split
  (each run has the tag `eval_split=validation`). There is no separate test set: with 150 flowers,
  splitting off another 20% would leave very few samples in each part.
- **Scaling inside a Pipeline.** Logistic Regression, SVM and KNN get `StandardScaler` in a
  `Pipeline`. The scaler is fitted on the training data only and is saved inside `model.joblib`, so the
  app scales its input the same way. Random Forest does not need scaling.
- **Each model logs its own parameters.** Random Forest logs `n_estimators`, `max_depth` and
  `random_state`, KNN logs `n_neighbors` and `weights`, and so on. Each run also logs `scaler`.
- **Metrics** (same names in every run): `accuracy`, `f1_macro`, `precision_macro`, `recall_macro`,
  `roc_auc_ovr_macro`.
- **ROC-AUC for SVM is not calculated.** A default `SVC` has no `predict_proba`, and multiclass ROC-AUC
  needs a probability for each class. `SVC(probability=True)` is deprecated in scikit-learn 1.9, so the
  SVM run gets the tag `roc_auc_ovr_macro = not calculated (no predict_proba)` instead of the metric. A 0
  would look like a real (terrible) score.
- **Artifacts per run:** `confusion_matrix.png`, `classification_report.txt` and `model.joblib`. Each
  run writes them to its own temporary folder, so one run cannot overwrite another's files before they
  are logged. Each run also logs an MLflow-format model (`mlflow.sklearn.log_model`), which is the
  one used for the registry.
- **`skops_trusted_types`.** MLflow 3.18 saves sklearn models with skops, which refuses the Random
  Forest tree and the KNN KD-tree types unless they are marked as trusted. We trained these models in
  the same script, so trusting them is safe.
- **Winner:** `max(results, key=f1_macro)`. On a tie, the model listed first wins.
- **Registration happens once, after the loop**, and only for the winner:
  `mlflow.register_model(best["model_uri"], "IrisModel")`. The first call creates `IrisModel` version 1, and
  each later run of the script adds a new version.
- **Self-check:** at the end the script loads `app/model.joblib` and checks that it predicts the
  same as the winning model.

Result of a fresh run (validation split):

| Model | f1_macro | accuracy |
|---|---|---|
| **Random Forest** | **0.9629** | **0.9667** |
| SVM | 0.9286 | 0.9333 |
| KNN | 0.9286 | 0.9333 |
| Logistic Regression | 0.8963 | 0.9000 |

Validation has only 30 flowers, so one wrong prediction moves accuracy by 0.033. The ranking can change
with a different `random_state`. A stratified split was tried first and gave a three-way tie at 0.8997.

## 4. Questions from the assignment

**Experiment, run, registered model version: what is the difference?**
An experiment (`iris-model-zoo`) groups related work. A run is one training attempt inside it, with
its parameters, metrics, tags and artifacts. One execution of the script adds 4 runs. A registered model
version is a model we picked for reuse: `IrisModel` version N points to the MLflow model logged by one
specific run. All runs stay in the experiment, but only the winners get versions.

**Why must `app/model.joblib` match the run ID in `app/model_meta.json`?**
The run ID is how we trace the model in the app back to its parameters, metrics and confusion matrix in
MLflow. If the two files came from different runs, the footer would show the scores of a model the app
is not using. The script writes both files from the same `best` record, one after the other.

**Project version vs registry version?**
`v1.0.0` is a label we choose and set as a tag. The registry version (1, 2, 3...) is a number MLflow
assigns each time we register. `model_meta.json` stores both, under separate keys (`version` and
`registry_version`).

**Why SQLite and a server instead of `./mlruns`?**
The Model Registry needs a database backend. Training and the UI both use the server on port 5000, so
they read and write the same `mlflow.db`. If they used different stores, the UI would look empty.

## 5. Demo script

1. Terminal 1: start `mlflow server ...`, open http://localhost:5000.
2. Terminal 2: `python train_model.py`. Point at the 4 result lines and the "Best model" line.
3. MLflow UI → `iris-model-zoo`: 4 new runs. Open Random Forest and SVM: parameters, metrics, the
   `version` tag, the SVM ROC-AUC tag, then the confusion matrix and report under Artifacts.
4. Compare the runs on `f1_macro` (select all 4 → Compare) to show why Random Forest won.
5. Models tab → `IrisModel`: the new version and the run it links to (same ID as in `model_meta.json`).
6. Open `app/model_meta.json`.
7. `streamlit run app/app.py`: make a prediction and show the footer.
