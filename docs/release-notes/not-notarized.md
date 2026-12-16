
## macOS blocks the download

This build is not notarized by Apple. If you downloaded it with a browser, macOS refuses to load the libraries until you remove the mark that the browser set. For the unpacked directory:

```sh
xattr -dr com.apple.quarantine metalcl-*
```
