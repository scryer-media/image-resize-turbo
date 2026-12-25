# Security policy

## Supported versions

Only the latest published release of `image-resize-turbo` receives fixes.

## Reporting a vulnerability

Please do not open a public issue for security problems. Report privately
through GitHub at
<https://github.com/scryer-media/image-resize-turbo/security/advisories/new>
(the Security tab, "Report a vulnerability"). A fix ships as a new release of
the crate, credited to you unless you ask otherwise.

## What counts

A program that resizes pictures from elsewhere passes on sizes and bytes that
others chose. A panic, an access outside a buffer or a hang on any size, stride,
buffer or row is a security report and is handled as such. So is a resize that
holds more memory than `ResizeOptions::max_memory` allows it. Include the sizes,
the pixel layout and the kernel if you can.
