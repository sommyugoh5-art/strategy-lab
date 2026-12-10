# Strategy Lab: from Downloads to a live Cloud Run link

About 45-60 minutes, most of it waiting for builds. Same machine, tools and GCP project as Project 2 (`uv`, `git`, `gcloud` are already installed). Type every command in **Terminal**, one block at a time.

## 1. Unzip (2 min)

```bash
cd ~/Downloads
unzip strategy-lab-final.zip -d ~/
cd ~/strategy-lab-final
ls
```

You should see `app.py`, `DESIGN.md`, `README.md`, `evals`, `tests` and more. The zip includes `.env` with your Tiingo, FRED and project settings. It is gitignored, so it never reaches GitHub.

## 2. Install and sign in (5 min)

```bash
uv sync
gcloud config set project ieor-4570-f26-snu2003
gcloud auth application-default login
```

The last command opens a browser: sign in with your Columbia account and allow access.

## 3. Check it works locally (5 min)

```bash
uv run pytest -q
```

Expect `30 passed`. Then start the app:

```bash
uv run python app.py
```

Open http://127.0.0.1:8000, type `HYG`, press **Run study**, wait for Step 2, press **Approve & run the final test**. You should see the verdict, the table and three charts. Stop the app with `Ctrl+C`.

## 4. Run the eval suite with the real agents (10-15 min)

```bash
uv run python evals/run_evals.py
```

It prints PASS or FAIL per case and writes `evals/results.md`. **Send me the table it prints.** It contains the measured seconds, tokens and cost per study, which go into DESIGN.md's Token cost and Evaluation sections and the README.

## 5. Put it on GitHub (5 min)

1. On github.com, click **New repository**. Name: `strategy-lab-final`. Private. Do **not** add a README, .gitignore or license. Click **Create repository**.
2. In Terminal, inside `~/strategy-lab-final`:

```bash
git init
git add .
git commit -m "Strategy Lab: final project"
git branch -M main
git remote add origin https://github.com/sommyugoh5-art/strategy-lab-final.git
git push -u origin main
```

3. Check that `.env` is **not** in the repo on github.com. It shouldn't be, because `.gitignore` excludes it.
4. On the repo page: **Settings → Collaborators → Add people**. Add `codeboi07`, `bhuvighosh3`, `nniishhh` and `x`.

## 6. Deploy to Cloud Run with continuous deployment (15-20 min)

1. Go to console.cloud.google.com, check that the project is **ieor-4570-f26-snu2003**, and open **Cloud Run**.
2. Click **Deploy container**, then choose **Continuously deploy from a repository (source or function)**, then **Set up with Cloud Build**.
3. **Repository:** provider GitHub, then repository `sommyugoh5-art/strategy-lab-final`. Authorize the GitHub app if asked, as in Project 2. Click **Next**.
4. **Build configuration:** branch `^main$`, build type **Dockerfile**, source location `/Dockerfile`. Click **Save**.
5. **Service name:** `strategy-lab-final`. **Region:** `us-east1`.
6. **Authentication:** **Require authentication** (your organization blocks public access).
7. Open **Container(s), Volumes, Networking, Security**:
   - **Container port:** `8080`.
   - **Resources:** Memory `2 GiB`, CPU `2`.
   - **Request timeout:** `600` seconds.
   - **Variables & Secrets**, add three: `TIINGO_API_KEY` and `FRED_API_KEY` (copy the values from your `.env` file), and `GOOGLE_CLOUD_PROJECT` = `ieor-4570-f26-snu2003`.
8. **Revision scaling:** minimum instances `0`, **maximum instances `1`**. A study waiting for approval lives in that one instance's memory, so there must be only one. Turn on **Session affinity** if you see it.
9. Click **Create**. The first build takes 5-10 minutes. Watch it under **Cloud Build → History**.

## 7. Open it to Columbia accounts with IAP (5 min)

This works as it did in Project 2:

1. Open the service in Cloud Run and go to the **Security** tab.
2. Turn on **Identity-Aware Proxy (IAP)** and save.
3. Under IAP access, add principal `columbia.edu` (domain) with role **IAP-secured Web App User**.
4. Open the service URL. Sign in with Columbia, then run `HYG` and approve. If it says the agents could not run, the service account needs the **Vertex AI User** role. It had it for Project 2, so check that the service uses the same default compute service account.

## 8. Finish the repo (10 min)

1. Copy the service URL, which looks like `https://strategy-lab-final-xxxxx.us-east1.run.app`.
2. Paste it into `submission.json` (`deploy_url`) and into `README.md` (the **Deployed agent** line).
3. Replace `DESIGN.md` with your handwritten version, then check the length:

```bash
wc -w DESIGN.md
```

It must be **1,000 or fewer**.

4. Add the eval results and push:

```bash
git add .
git commit -m "Deploy URL, eval results, design doc"
git push
```

That push triggers a new build automatically, which is the continuous deployment working. You can watch it in Cloud Build → History.

## 9. Submit

Submit `https://github.com/sommyugoh5-art/strategy-lab-final`.

## If something breaks

- **`uv sync` fails:** run `uv --version`. If uv is missing, install it with `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- **The agents could not run** locally: rerun `gcloud auth application-default login`.
- **The study is not waiting for approval:** the instance restarted or more than 45 minutes passed. Run the study again.
- **Price data errors on Cloud Run:** check the two API key variables in step 6.7. The app falls back to the cached data for HYG, SPY, IEF and LQD.
