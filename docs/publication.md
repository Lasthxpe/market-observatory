# Review and publish the journal

The project has two audiences. The repository holds the simulator, reproducible examples, technical guides and [research entries](../research/README.md). GitHub Pages serves a small reading site. The local trading dashboard stays on each reader’s machine.

## Local preview

Use CPython 3.13 at the checkout root. These commands use only the standard library. The site needs no package installation, simulator process, prior runs or network connection.

```sh
python site/build.py
python site/preview.py
```

Open [the local journal](http://127.0.0.1:8042/market-observatory/). The server binds only to loopback and serves the reviewed files from memory. Ctrl+C stops it. Use `--port 8043` if necessary. After an edit, stop the preview, review the changed inputs, rebuild and restart. Opening the HTML directly as a file will miss project-prefixed assets.

The build writes `_site/`. It checks a fixed set of inputs, generates the index and detail pages from the same Markdown, and verifies the file list and bytes. Any unknown output stops the build. Inspect unexpected files privately before rebuilding in a clean checkout. Run analysis and tests with Python’s `-B` flag to keep bytecode caches out of the reviewed inputs. The four optional analysis modules in the research directory are never read by the journal builder. No private directory belongs inside `site/`, `research/` or `_site/`.

## Review gates

1. Review the repository diff, the index and every new path, including file sizes and history. Check for generated runs, archives, machine-specific information, keys, links and hidden content. Ignore rules only help with new files. Never use a repository containing private history as a publication source.
2. Follow the [entry guide](../research/README.md). Draft outside the checkout. Record the question, evidence, alternatives and prior wording of corrections. Confirm the author disclosure and AI roles. The README, template and standalone reports must agree with [the shared text](../site/disclosure.txt). Revise it wherever necessary if credentials, contributions or review status change.
3. Review changes to the explicit input list in [the builder](../site/build.py). Every page template, asset, report, builder, verifier, preview script, README and research guide is pinned in [reviewed.json](../site/reviewed.json). `python site/build.py --hashes` prints proposed SHA-256 values over UTF-8 text normalized to LF. Independently inspect the changed text first. Edit only the reviewed entries, preserving the exact path list. This list detects accidental drift. Anyone who can change the builder or both files could also change the check.
4. Run the checks below and compare both build inventories. Verify all deep links, the title and disclosure on direct visits, keyboard use, narrow layouts, both resting-price examples and script-free reading. Check each report against its evidence. The private audit and evidence records must remain outside the public repository.

```sh
python site/verify.py
python site/build.py
python site/build.py
python site/build.py --check
```

The verifier uses temporary synthetic inputs. A platform may skip real symbolic-link creation if the OS prohibits it. Review skipped tests. The [CPU workflow](../.github/workflows/cpu.yml) has read-only repository access and no deployment job. It tests market and policy fixtures in memory. Standard Windows runners list [14 GB of storage](https://docs.github.com/en/actions/reference/runners/github-hosted-runners), below the simulator’s 20 GB free-space guard. Use the [local quick start](../README.md#try-a-257-tick-cpu-market) and full test suite on a machine with adequate headroom.

## Deploy a reviewed revision

The [journal](https://lasthxpe.github.io/market-observatory/) uses the repository’s project subpath. Check the deployed revision and links after each release. The [manual workflow](../.github/workflows/pages.yml) follows [GitHub’s custom Pages guidance](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages). The deployment needs an approved public repository revision and the author’s permission.

1. Confirm the repository is [Lasthxpe/market-observatory](https://github.com/Lasthxpe/market-observatory) and its default branch is still `main`. Reconcile upstream changes with the approved files. Preserve existing history. Review licensing, attribution, source inventory, numerical claims and both workflows before making the source public.
2. Once the reviewed files are present on `main`, open **Settings → Pages → Build and deployment** and choose **GitHub Actions** as the source. Review the `github-pages` environment and allow deployments from the default branch. Keep the project subpath and use no custom domain. See [GitHub’s source settings](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).
3. In **Actions → Publish reviewed journal → Run workflow**, select `main`. Confirm the revision before starting it manually. Both jobs require an explicit dispatch, the expected repository and the default branch. A push, pull request or CPU run cannot deploy the journal. The build verifies the list before uploading only `_site/`. Only the deploy job has Pages and identity-token write access.
4. Check the environment URL returned by the deployment and treat it as authoritative. Verify the homepage, direct experiment URLs, styles, icon, About, methods and corrections. If the host or path differs, review `HOST`, `PREFIX`, the repository links and documentation. Rebuild and test at the actual prefix before announcing it. Record the reviewed revision, Pages URL and checks privately.

## Rollback

Stop further manual dispatches. Identify the last reviewed good source revision. Restore the affected templates, assets, reports, builder and input digests together as a new reviewed change on top of current history. Preserve any required correction notice and revision log. Recheck the diff and clean artifact, then manually deploy the restored revision and verify the reported URL again. If restricted data was exposed, take the site offline through the repository owner, assess repository and artifact exposure, and revoke affected credentials. A replacement deployment cannot retract earlier copies.

The site uses system fonts, original local SVG drawings and native HTML controls. No third-party font, script, analytics or simulator data is bundled. Review any future third-party assets and dependencies for attribution and permission to redistribute before adding them.
