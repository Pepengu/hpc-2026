{
  description = "Parallel computing assignments (MPI, Rayon, OpenCL)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay.url = "github:oxalica/rust-overlay";
  };

  outputs = { self, nixpkgs, flake-utils, rust-overlay, ... }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        overlays = [ (import rust-overlay) ];
        pkgs = import nixpkgs { inherit system overlays; };
        rustToolchain = pkgs.rust-bin.stable.latest.default.override {
          extensions = [ "rust-src" ];
        };

        libclang = pkgs.llvmPackages.libclang;
      in
      {
        devShell = pkgs.mkShell {
          buildInputs = with pkgs; [
            rustToolchain
            mpich
            ocl-icd
            intel-compute-runtime
            cmake
            pkg-config
            libclang
            llvm
          ];

          LIBCLANG_PATH = "${libclang.lib}/lib";
          OCL_ICD_VENDORS = "${pkgs.intel-compute-runtime}/etc/OpenCL/vendors";
          shellHook = ''
            echo "Rust + MPI + OpenCL dev environment ready"
            rustc --version
          '';
        };
      });
}
