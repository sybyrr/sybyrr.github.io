# sybyrr.github.io

This repository contains the source of my homepage, <https://sybyrr.github.io>. I build it with [Hugo](https://gohugo.io) and the [PaperMod](https://github.com/adityatelange/hugo-PaperMod) theme. Every push to `main` publishes the site through GitHub Actions.

## Preview

```bash
git clone --recurse-submodules https://github.com/sybyrr/sybyrr.github.io.git
brew install hugo
hugo server
```

## Add a blog post

Each post is a folder, `content/blog/<slug>/`, that holds `index.md` and its images. The import script creates the folder from a velog post, a Notion page, or a Markdown file, and downloads the images.

```bash
python3 tools/import_post.py velog  <velog URL>  --slug ppo-1 --category 강화학습
python3 tools/import_post.py notion <Notion URL> --slug ppo-1 --category 강화학습
python3 tools/import_post.py file   post.md      --slug ppo-1 --category 강화학습 --title "PPO (1)"
```

After the import, the script builds the site and compares the number of formulas, images, and code blocks on the page with the source. Add `--update` to replace the text and images of an existing post.

Formulas use `$...$` and `$$...$$`. Hugo turns them into KaTeX during the build, and the build stops if a formula has an error.

## Other pages

- `content/projects/<repo>/`: one page per project
- `content/cv/`: the CV as a PDF and as page images for phones. `tools/update_cv.sh` rebuilds both from the LaTeX source without the phone number and with a placeholder instead of the photo
- `hugo.yaml`: the introduction on the home page, the menu, and the site settings
