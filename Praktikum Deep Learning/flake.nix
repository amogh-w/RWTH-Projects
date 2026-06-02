{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-23.11";
  inputs.nixpkgs-unstable.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  inputs.nosys.url = "github:divnix/nosys";
  inputs.systems.url = "path:flake/systems.nix";
  inputs.systems.flake = false;

  outputs =
    inputs @ { nosys
    , nixpkgs
    , nixpkgs-unstable
    , # <---- This `nixpkgs` still has the `system` e.g. legacyPackages.${system}.zlib
      ...
    }:
    let
      outputs = import flake/outputs.nix;
    in
    nosys inputs outputs;
}
