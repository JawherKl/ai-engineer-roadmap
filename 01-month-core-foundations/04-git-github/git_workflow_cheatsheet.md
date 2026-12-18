# Git & GitHub Workflow — AI Engineer Edition

## Daily Loop
```bash
git switch -c feat/month1-eda        # branch per feature
git add -p                           # stage in hunks, review diff
git commit -m "feat(eda): add churn segmentation analysis"
git push -u origin feat/month1-eda
# Open PR → self-review → squash merge → delete branch
```

## Conventional Commits
| Prefix | Use |
| :--- | :--- |
| `feat:` | New feature / module |
| `fix:` | Bug fix |
| `docs:` | README / notes |
| `refactor:` | No behavior change |
| `test:` | Tests |
| `chore:` | Dependencies / config |

## Undo Cheatsheet
```bash
git restore <file>                  # discard working tree changes
git restore --staged <file>         # unstage
git commit --amend -m "better msg"  # fix last commit (not pushed)
git revert <sha>                    # safe undo of pushed commit
git reset --soft HEAD~1             # uncommit, keep changes staged
git stash / git stash pop           # park work temporarily
```

## Rebase vs Merge
- Feature branch → `main`: rebase locally (`git pull --rebase origin main`) to keep linear history.
- Shared branches: never force-push; use merge or PR squash.

## Data & ML Repo Hygiene
`.gitignore` essentials:
```gitignore
__pycache__/
*.pyc
.ipynb_checkpoints/
.env
.venv/
data/raw/
*.csv
*.parquet
outputs/
models/*.pt
models/*.pkl
.DS_Store
```

## PR Checklist
- [ ] Descriptive title + linked issue
- [ ] Code runs locally (`python ...` output attached)
- [ ] No secrets, no large data files committed
- [ ] README/notes updated if behavior changed
- [ ] Self-reviewed diff

## Useful Inspections
```bash
git log --oneline --graph --decorate
git diff main...HEAD --stat
git blame path/to/file.py
```
