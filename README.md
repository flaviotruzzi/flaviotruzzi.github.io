# flaviotruzzi.github.io

A small static site built with [Hugo](https://gohugo.io/). No theme, no plugins.

## Everyday use

```bash
brew install hugo          # once
hugo server -D             # preview at http://localhost:1313, drafts included
hugo new posts/my-post.md  # start a post, then remove "draft: true" to publish it
```

## Where things are

- `content/about.md`: the About page and the paper list
- `content/posts/`: new posts, listed on the home page
- `content/archive/`: the old posts
- `hugo.toml`: title, menu and links
- `layouts/`, `assets/css/main.css`: the design

For math, add `math: true` to a post's front matter and write `\( inline \)` or `$$ display $$`.

Pushing to `master` builds and publishes the site through `.github/workflows/pages.yml`.
