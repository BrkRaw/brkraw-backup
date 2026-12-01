# brkraw-backup

CLI plugin that adds `brkraw backup`: archive raw Bruker ParaVision study
folders as zip files, check them, and repair or retire them safely.

brkraw-backup never deletes a raw folder. When an archive has passed
`verify --level content`, you delete the raw folder yourself.

Current version: 0.3.0rc1

See the project README for installation and the command reference. Release
maintainers: see [Releasing](dev/releasing.md).
