# haru-4b verification — everything runs with cwd = haru_mlx/, so the
# installed haru_mlx package wins over the repo directory (the repo root
# shadows it as a namespace package and assets silently vanish).

PY := $(abspath .venv/bin/python)

.PHONY: test verify import server client-build

test:  ## pytest without a checkpoint (no weights needed)
	cd haru_mlx && $(PY) -m pytest tests -q

verify: test import  ## the gate before a commit

import:  ## the module imports from the installed package, assets resolve
	cd haru_mlx && $(PY) -c "import haru_mlx.haru_server as n; n.bundled_assets(); print('assets ok')"

server:  ## start the voice server exactly like talk.sh does
	./talk.sh

client-build:  ## rebuild the Swift CLI client
	cd haru_mlx/swift && xcrun swiftc -O -target arm64-apple-macos13.0 \
		Shared/*.swift CLI/main.swift -o .build/haru-client \
		-framework AudioToolbox -framework CoreAudio
