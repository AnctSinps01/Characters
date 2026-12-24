"""Train f9 from f8 EMA with 8/16/32 paired latent references in a 6:3:1 mix."""

from VAE.flow.train_e2e import main

if __name__ == "__main__":
    main(f9=True)
