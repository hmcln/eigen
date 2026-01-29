{
  description = "eigen — local word-vector playground (Python + marimo + SQLite)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };

        python = pkgs.python312;

        pyPkgs = ps: with ps; [
          marimo
          numpy
          pandas
          polars
          pyarrow
          scipy
          scikit-learn
          umap-learn
          matplotlib
          ipython
          rich
          tqdm
          sqlite-utils
          fasttext
          gensim
          smart-open
        ];

      in
      {
        devShells.default = pkgs.mkShell {
          name = "eigen";

          packages = [
            python
            pkgs.uv
            pkgs.sqlite
            pkgs.git
          ] ++ (pyPkgs python.pkgs);

          # Nice-to-have: makes local python tooling behave predictably in shells.
          env = {
            # Keep venv in the repo (works well with uv + editors)
            UV_VENV_PATH = ".venv";
            # Prevent pip/uv from doing user installs that escape the shell
            PIP_DISABLE_PIP_VERSION_CHECK = "1";
          };

          shellHook = ''
            echo "🔧 eigen devshell"
            echo " - Python: $(python --version)"
            echo " - uv:     $(uv --version 2>/dev/null || true)"
            echo " - sqlite: $(sqlite3 --version)"
            echo ""
            echo "Quickstart:"
            echo "  marimo edit"
            echo ""
            echo "If you want a project venv for extra deps:"
            echo "  uv venv"
            echo "  uv pip install -r requirements.txt"
          '';
        };
      });
}
