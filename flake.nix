{
  description = "motion-capture development shells";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      # `wgpu` dlopens these at run time, so they are found through LD_LIBRARY_PATH and not
      # through the linker. The drivers themselves are the host's, under /run/opengl-driver.
      gpuLibs =
        pkgs: with pkgs; [
          vulkan-loader
          libglvnd
        ];

      base = pkgs: {
        packages = with pkgs; [
          cargo
          rustc
          clippy
          rustfmt
          rust-analyzer
          pkg-config
          python3
          vulkan-tools
        ];
        LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath (gpuLibs pkgs);
        RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
      };
    in
    {
      devShells = forAllSystems (pkgs: {
        # Build, test, the doc and dependency checks, and a GPU the `wgpu` feature can open.
        default = pkgs.mkShell (base pkgs);

        # The default shell plus PyTorch, for tools/export_timm.py and golden-tensor parity
        # (BURN-3). Separate because torch is a large closure the ordinary loop never needs.
        torch = pkgs.mkShell (
          (base pkgs)
          // {
            packages = (base pkgs).packages ++ [
              (pkgs.python3.withPackages (
                ps: with ps; [
                  torch
                  timm
                  safetensors
                ]
              ))
            ];
          }
        );
      });

      formatter = forAllSystems (pkgs: pkgs.nixfmt-rfc-style);
    };
}
