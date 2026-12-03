# Publishing this project on GitHub (Windows)

The repository holds the code, the annotations and split, the results, the paper and the
proposal (about 27 MB). The images (about 1.5 GB) and the trained weights go into a **GitHub
release** of the same repository. Git itself refuses files over 100 MB and pushes over 2 GB,
while a release takes files of up to 2 GB each. The commands below are for PowerShell.

## 0. One-time setup

```powershell
winget install --id Git.Git -e
winget install --id GitHub.cli -e        # optional, but makes steps 5 and 6 one command each
```

Close and reopen PowerShell, then:

```powershell
git config --global user.name  "Your Name"
git config --global user.email "the-email-of-your-github-account@example.com"
gh auth login        # only if you installed GitHub CLI: GitHub.com > HTTPS > log in with a web browser
```

## 1. Put the repository folder next to your project

```powershell
Expand-Archive "$HOME\Downloads\fuzzy-river-plastic-detection.zip" -DestinationPath C:\ML_Workspace
cd C:\ML_Workspace\fuzzy-river-plastic-detection
```

## 2. Decide what goes public

* **Public or private?** A private repository is visible only to people you invite.
* **Student IDs.** The cover page of `docs\NN_Fuzzy_Project_Proposal.docx` lists your student
  IDs. For a public repository, delete it first if you do not want them online:
  `Remove-Item docs\NN_Fuzzy_Project_Proposal.docx`
* **Placeholders.** In `README.md`, replace `CSE ___` with your course code and
  `<your-username>` with your GitHub user name (`notepad README.md`).

## 3. Make the release files (dataset and weights)

Use the folder in which you ran the experiment:

```powershell
C:\ML_Workspace\venv\Scripts\activate
$PROJ = "C:\ML_Workspace\river_plastic_fuzzy"
python tools\package_release.py --dataset "$PROJ\data\yolo" --weights "$PROJ\weights"
```

This writes `release\dataset_yolo.zip` (split into parts if it would pass 1.9 GB),
`release\yolov8n_best.pt`, `release\yolov8s_best.pt` and `release\SHA256SUMS.txt`.
The `release` folder is ignored by git.

## 4. Commit

```powershell
git init -b main
git add .
git status          # check: no data\yolo, no release\, no .pt files in the list
git commit -m "Fuzzy confidence refinement for floating river plastic detection: code, results, paper"
```

## 5. Create the repository on GitHub and push

With GitHub CLI (use `--private` instead of `--public` for a private repository):

```powershell
gh repo create fuzzy-river-plastic-detection --public --source . --remote origin --push
```

Without GitHub CLI: on github.com click **New repository**, name it
`fuzzy-river-plastic-detection`, leave "Add a README", ".gitignore" and "license" **unticked**,
click **Create repository**, then:

```powershell
git remote add origin https://github.com/<your-username>/fuzzy-river-plastic-detection.git
git push -u origin main
```

The first push opens a browser window to sign in.

## 6. Attach the dataset and weights as a release

With GitHub CLI:

```powershell
gh release create v1.0 (Get-ChildItem release\*).FullName --title "v1.0: dataset, trained weights and paper results" --notes-file docs\RELEASE_NOTES.md
```

Without GitHub CLI: on the repository page click **Releases > Draft a new release**, type `v1.0`
under "Choose a tag" and click "Create new tag", give it a title, paste the text of
`docs\RELEASE_NOTES.md` into the description, drag every file from the `release` folder into
"Attach binaries", and click **Publish release**.

## 7. Check and share

* The repository page should show the README with the results table and figure.
* The Releases page should list the dataset zip(s), the two `.pt` files and `SHA256SUMS.txt`.
* Add your teammates under **Settings > Collaborators > Add people**.

Later changes: `git add .`, `git commit -m "what changed"`, `git push`.

## If something goes wrong

* **`git` or `gh` is not recognised**: close and reopen PowerShell after installing.
* **"LF will be replaced by CRLF" (or the reverse) during `git add`**: harmless; Git is only
  normalising line endings.
* **"File ... exceeds GitHub's file size limit of 100 MB"**: a large file slipped in. Remove it
  from the commit with `git rm --cached <file>`, add its folder to `.gitignore`, then
  `git commit --amend` and push again.
* **Sign-in fails**: GitHub does not accept your account password for git. Use the browser
  window that git opens, or `gh auth login`.
* **The release upload stops**: upload the files one at a time on the web page; each must be
  under 2 GB.
