# Licensing

**TokenStation5**, **TokenStation for Linux**, and the **ts5** inference engine are proprietary software (**All Rights Reserved; Patent Pending**) governed by the [TokenStation5 Personal Individual License](LICENSE.md), except for `ps5/`, `payloads/`, and the built PS5 console title, which are governed by [GPL-3.0-or-later](ps5/LICENSE) because the PS5 title links GPL-3.0 code.

**The default is the TokenStation5 Personal Individual License.** Anything in this repository that neither the table below nor a file's own header places under another license is governed by [LICENSE.md](LICENSE.md) (**All Rights Reserved; Patent Pending**). Everything authored by this project is copyright `ThatRetiredDude`. Separate third-party components retain their respective upstream licenses (see [NOTICE.md](NOTICE.md)).

## Who May Use TokenStation5 (and TokenStation for Linux) Without a Separate Written Agreement

- **Natural Human Individuals Only (Private Home Use):** Official releases provided by `ThatRetiredDude` may be run solely by an individual human person in their private capacity on hardware they personally own at home, for private, unpaid, non-business use, strictly subject to [LICENSE.md](LICENSE.md).
- **Zero Organizations, Nonprofits, Foundations, Labs, or Governments:** **No legal entity or organization of any kind** is licensed under [LICENSE.md](LICENSE.md) — including corporations, startups, LLCs, **501(c)(3) and 501(c)(6) nonprofits, foundations, trade associations (e.g., corporate consortia / open-source foundations), universities, academic or corporate-sponsored research labs, and government or military agencies** — regardless of tax-exempt status or whether fees are charged.
- **No Redistribution, Forks, or Broad Patent Grant:** Redistribution, mirroring, public forks, derivative works, hosted/shared services, and reverse engineering of software governed by [LICENSE.md](LICENSE.md) are prohibited. No standalone patent license is granted; systems and methods are **patent pending**.

## Commercial & Organizational Authorization Requirement

Any commercial use, commercial distribution, commercial hosting, or **any use by or on behalf of any organization, nonprofit, foundation, academic institution, or government entity** of software governed by [LICENSE.md](LICENSE.md) requires separate prior written authorization from the copyright holder (`ThatRetiredDude`).

Per [LICENSE.md](LICENSE.md), valid authorization **must** be executed on **physical paper** bearing **both**:

1. the licensor's **handwritten wet-ink signature**, and
2. **physical, in-person, non-digital notarization** (physical notary seal/stamp and handwritten wet-ink notary signature).

No electronic signature, e-notarization, remote online notarization (RON), email, or other digital approval is valid.

## License Map

| Part | License | Notes |
| --- | --- | --- |
| `engine/` (`ts5`: source, shaders, tests, design doc) | [TokenStation5 Personal Individual License](LICENSE.md) | All rights reserved; patent pending. Contains no GPL code. |
| `scripts/`, `docs/`, `models.tsv`, `known-good.tsv`, `README.md`, `.github/` | [TokenStation5 Personal Individual License](LICENSE.md) | All rights reserved; patent pending. Contains no GPL code. |
| The Linux `ts5` / TokenStation for Linux binaries & packages | [TokenStation5 Personal Individual License](LICENSE.md) | All rights reserved; patent pending. Built from `engine/` plus Mbed TLS (Apache-2.0) and the Mozilla CA bundle (MPL-2.0, unmodified data); see [NOTICE.md](NOTICE.md). Links no GPL code. |
| `ps5/` (title main, dashboard, voice, Tailscale client `ps5/ts`, tunnel glue `ps5/wg`, libc shims, build scripts, import checker) | [GPL-3.0-or-later](ps5/LICENSE) | Links `ts5` with `PS5_Vulkan` and the PS5 payload SDK, which are GPL-3.0-or-later. |
| `payloads/` (small diagnostic payloads for the jailbreak's ELF loader) | [GPL-3.0-or-later](ps5/LICENSE) | Built with the PS5 payload SDK, which is GPL-3.0-or-later. |
| The built PS5 title (`eboot.bin`, `sce_module/libc.prx`) | [GPL-3.0-or-later](ps5/LICENSE), as a whole | See below. |
| `third_party/whisper.cpp/` (whisper.cpp and ggml, for speech to text) | [MIT](third_party/whisper.cpp/LICENSE), as vendored | Third-party code, copied unchanged by `scripts/vendor-whisper.sh`. Linked into the PS5 title, not into the Linux `ts5` binary. |
| `third_party/kokoro.cpp/` (Kokoro-82M's model code, for spoken replies) | [MIT](third_party/kokoro.cpp/LICENSE), as vendored | Third-party code, copied by `scripts/vendor-kokoro.sh` with our patch (espeak-ng and Highway out). Linked into the PS5 title, not into the Linux `ts5` binary. |
| `third_party/lwip/`, `third_party/wireguard-lwip/` (network stack and tunnel under the Tailscale client) | [BSD-3-Clause](third_party/lwip/COPYING), [BSD-3-Clause](third_party/wireguard-lwip/LICENSE) with MIT and public-domain crypto files, as vendored | Third-party code, copied by `scripts/vendor-wireguard.sh`. Linked into the PS5 title only. |
| `third_party/qrcodegen/` (the sign-in QR codes) | MIT, as vendored | Third-party code. Linked into the PS5 title only. |
| Any other file under `third_party/` | Its own license, in its folder | Third-party code retains its upstream license. |
| `ps5/ui/font.bin` (dashboard glyphs) | SIL OFL 1.1 (Inter) and the Bitstream Vera license (DejaVu Sans Mono) | Rendered from those fonts by `ps5/ui/make_font.py`; see [NOTICE.md](NOTICE.md). |
| `ps5/tts/lexicon.bin` (word pronunciations) | Apache-2.0 (misaki) and BSD-style (CMUdict) data, in our format | Built by `scripts/pack-g2p-lexicon.py`; see [NOTICE.md](NOTICE.md). |
| `licenses/` | Each text is its license's own | Full license texts [NOTICE.md](NOTICE.md) refers to; every title build carries them. |
| The TokenStation5 name, logo, and `ps5/sce_sys/icon0.png` | All rights reserved (`ThatRetiredDude`) | Brand assets; not licensed for third-party use, forks, or rebranding. |
| Model weights (GGUF and whisper/Kokoro files) | Each model's own license | Not part of this repo or any build; downloaded by the user. [NOTICE.md](NOTICE.md) lists the terms of the models in `models.tsv` (Gemma 3 and Llama have use restrictions of their own). |
| Online services (Tavily, Hugging Face, Tailscale) | Their own terms | Used with the user's own account or key; no code of theirs is here. |
| Everything else in this repository | [TokenStation5 Personal Individual License](LICENSE.md) | All rights reserved; patent pending. The default for anything no row or file header covers. |

Third-party code that ends up in the source or the binaries, and the notices it needs, is listed in [NOTICE.md](NOTICE.md).

## The PS5 Title Is GPL-3.0 as a Whole

The PS5 title is one program made of `ts5`, the files in `ps5/`, whisper.cpp, kokoro.cpp, lwIP, wireguard-lwip, qrcodegen, Mbed TLS, RADV, and `PS5_Vulkan`'s and the payload SDK's GPL-3.0 code. The GPL requires a distributed program like that to be licensed under the GPL as a whole. The copyright holder therefore also grants `GPL-3.0-or-later` on the `engine/` source **solely** as part of a distributed built PS5 title and its Corresponding Source. So:

- Whoever distributes the built PS5 title must offer its complete Corresponding Source under `GPL-3.0-or-later`, including the `engine/` source it was built from.
- Anyone who receives the built PS5 title receives `GPL-3.0-or-later` rights to that `engine/` source under the GPL's copyleft conditions, meaning anything built from it and distributed must also be `GPL-3.0-or-later` with its complete source published.
- `engine/` on its own, outside the PS5 title (including **TokenStation for Linux** and standalone `ts5` builds), is governed exclusively by the [TokenStation5 Personal Individual License](LICENSE.md) (**All Rights Reserved; Patent Pending**). Any commercial, closed-source, or organizational use requires prior physical-paper, wet-ink, in-person notarized authorization from `ThatRetiredDude`.

To keep the boundary clean:

- Do not copy code from `PS5_Vulkan`, the payload SDK, PS5LM, or any other GPL project into `engine/`, `scripts/`, or `docs/`. GPL code goes in `ps5/` and `payloads/` only.
- MIT, BSD, Apache-2.0, and zlib code may go in `engine/` if its notice is added to [NOTICE.md](NOTICE.md).
- Accepting outside contributions to `engine/` requires a contributor agreement transferring or granting rights sufficient for `ThatRetiredDude` to license them under [LICENSE.md](LICENSE.md) and separate written authorizations.

## When Distributing a Built PS5 Title

Every published build of the PS5 title (a CI artifact, a catalog release, a zip) must carry, in the title folder or next to it:

- a copy of [ps5/LICENSE](ps5/LICENSE), [NOTICE.md](NOTICE.md), and [`licenses/`](licenses), and
- the source: the commit of this repo it was built from and the pinned revisions `ps5/setup.sh` names, or a written offer of them (GPL section 6).

A catalog entry for the PS5 title should name its license as GPL-3.0 (or `Unlicensed` where required by catalog SPDX detection; see [`docs/STORE.md`](docs/STORE.md)).

## Trademarks

This project is independent and is not affiliated with or endorsed by Sony Interactive Entertainment, AMD, Tailscale Inc., or any model maker. "PlayStation" and "PS5" are trademarks of Sony Interactive Entertainment; "RDNA" and "AMD" are trademarks of Advanced Micro Devices, Inc.; "Tailscale" is a trademark of Tailscale Inc.; model names belong to their makers.
