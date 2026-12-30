from __future__ import annotations

import os
import pickle
import dcor
import numpy as np
import pandas as pd
import torch

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import FuncFormatter
#from matplotlib.colors import LogNorm

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

#from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter, map_coordinates

from allegro_graph_pipeline import (
    create_torch_graph,
    get_allegro_model_transforms,
    intersect_graphs,
    transform_ase_atoms,
)
from distance_correlation import evaluate_distance_correlation_matrix_bootstrap
from icoxx_graph import Icoxx2Graph

from pymatgen.core import Structure

default_dtype: torch.dtype = torch.float32
torch.set_default_dtype(default_dtype)

matplotlib.rcParams['pdf.fonttype'] = 42
#plt.rcParams["font.family"] = "Arial"




class AllegroEijIcoxxAnalyzer:
    """Load a structure table, run the Allegro model, and analyze Eij/ICOXX relationships."""

    def __init__(self, df_path: str, model_path: str, device: torch.device) -> None:
        """Initialize the analysis object and prepare the model and dataframe."""
        self.df_path: str = df_path
        self.model_path: str = model_path
        self.device: torch.device = device
        self.process_df_and_model()

        # paths of where the analysis results are stored to distiguish results from each other
        self.lp=os.path.join(os.getcwd(), 'LinearProbe')
        if not os.path.isdir(self.lp):
            os.mkdir(self.lp)

        self.EijAnalysis=os.path.join(os.getcwd(), 'EijAnalysis')
        if not os.path.isdir(self.EijAnalysis):
            os.mkdir(self.EijAnalysis)


    def output_dir(self, base_dir: str, sym: bool) -> str:
        """Return (and create) the ``sym`` or ``nonsym`` subfolder of ``base_dir``."""
        out_dir = os.path.join(base_dir, "sym" if sym else "nonsym")
        os.makedirs(out_dir, exist_ok=True)
        return out_dir


    def process_df_and_model(self) -> None:
        """Load the structure dataframe and initialize the Allegro model transforms."""
        df = pd.read_csv(self.df_path)
        df["struc_dir"] = df["mat_path"].apply(lambda x: os.path.join(x, "CONTCAR.gz"))
        df["ICOHP_dir"] = df["mat_path"].apply(lambda x: os.path.join(x, "ICOHPLIST.lobster.gz"))
        df["ICOBI_dir"] = df["mat_path"].apply(lambda x: os.path.join(x, "ICOBILIST.lobster.gz"))
        self.df = df

        model, transforms=get_allegro_model_transforms(model_path=self.model_path, device=self.device)
        self.model=model
        self.transforms=transforms


    def get_Eijs_XijFeats_icoxxs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract matching Allegro Eij values and ICOXX features across all structures.

        The symmetric Eij and edge features (average of the i -> j and j -> i
        edges) are also stored as ``self.symEijs`` and ``self.symEijFeats``.
        """
        mat_id_chunks: list[torch.Tensor] = []
        Eij_chunks: list[torch.Tensor] = []
        EijFeats_chunks: list[torch.Tensor] = []
        symEij_chunks: list[torch.Tensor] = []
        symEijFeats_chunks: list[torch.Tensor] = []
        icohp_chunks: list[torch.Tensor] = []
        icobi_chunks: list[torch.Tensor] = []
        d_chunks: list[torch.Tensor] = []

        #
        for mat_id, cont_path, icohp_path, icobi_path in zip(
            self.df['id'].values,
            self.df["struc_dir"].values,
            self.df["ICOHP_dir"].values,
            self.df["ICOBI_dir"].values,
        ):
            ase_atoms, data = transform_ase_atoms(
                structure_path=cont_path,
                transforms=self.transforms,
                device=self.device,
            )
            with torch.no_grad():
                output = self.model(data)

            g_allegro = create_torch_graph(ase_atoms=ase_atoms, output=output)
            g_icoxx = Icoxx2Graph(bond_length_cutoff=6).get_graph(
                path_to_structure=cont_path,
                path_to_icohplist=icohp_path,
                path_to_icobilist=icobi_path,
            ).to(self.device)
            g_intersect = intersect_graphs(g1=g_allegro, g2=g_icoxx, edge_key="edge_cell_shift")

            Eij_chunks.append(g_intersect.edata['g1_edge_energy'].cpu()); # [# edges, 1]
            EijFeats_chunks.append(g_intersect.edata['g1_edge_features'].cpu()) # [# edges, # channels]
            symEij_chunks.append(g_intersect.edata['g1_sym_edge_energy'].cpu()) # [# edges, 1]
            symEijFeats_chunks.append(g_intersect.edata['g1_sym_edge_features'].cpu()) # [# edges, # channels]
            icohp_chunks.append(g_intersect.edata['g2_ICOHPs'].unsqueeze(-1).cpu()) # [# edges, 1]
            icobi_chunks.append(g_intersect.edata['g2_ICOBIs'].unsqueeze(-1).cpu()) # [# edges, 1]
            d_chunks.append(g_intersect.edata['g2_bond_dist'].unsqueeze(-1).cpu()) # [# edges, 1]
            mat_id_chunks.append(np.array([mat_id]*g_intersect.num_edges))

        self.ids = np.concatenate(mat_id_chunks) 
        self.Eijs = torch.cat(Eij_chunks, dim=0).float().cpu() # [# edges, 1]
        self.EijFeats = torch.cat(EijFeats_chunks, dim=0).float().cpu() # [# edges, # channels]
        self.symEijs = torch.cat(symEij_chunks, dim=0).float().cpu() # [# edges, 1]
        self.symEijFeats = torch.cat(symEijFeats_chunks, dim=0).float().cpu() # [# edges, # channels]
        self.icohps = torch.cat(icohp_chunks, dim=0).float().cpu() # [# edges, 1]
        self.icobis = torch.cat(icobi_chunks, dim=0).float().cpu() # [# edges, 1]
        self.d = torch.cat(d_chunks, dim=0).float().cpu() # [# edges, 1]
        return self.ids, self.Eijs, self.EijFeats, self.icohps, self.icobis, self.d


    def PCA_Xij(self) -> np.ndarray:
        """Standardize the xij features and project it into a 2D PCA space."""
        scaler = StandardScaler()
        EijFeats_scaled = np.array(scaler.fit_transform(self.EijFeats), dtype=np.float32)

        # PCA
        pca = PCA(n_components=2)
        self.EijFeats_pca = pca.fit_transform(EijFeats_scaled)
        return pca.explained_variance_ratio_


    def PCA_symXij(self) -> np.ndarray:
        """Standardize the symmetric xij features and project them into a 2D PCA space."""
        scaler = StandardScaler()
        symEijFeats_scaled = np.array(scaler.fit_transform(self.symEijFeats), dtype=np.float32)

        # PCA
        pca = PCA(n_components=2)
        self.symEijFeats_pca = pca.fit_transform(symEijFeats_scaled)
        return pca.explained_variance_ratio_


    def plot_Eij_d(
        self,
        save_plot: bool = True,
        Eij_icoxx_plot_name: str = "Eij_vs_distance",
        extension: str = '.png',
        dpi: float = 400,
        sym: bool = False,
    ) -> tuple[float, float]:
        """Plot Eij against bond distance and return correlation metrics.

        Args:
            save_plot: If True, save the figure to disk.
            Eij_icoxx_plot_name: File name used when saving the figure.
            dpi: Resolution used for saved plots.
            extension: File extension to append to the plot filename, including the leading dot (e.g., ".png").
            sym: If True, use the symmetric Eijs and save the outputs in the "sym" subfolder with a "_sym" file-name suffix (otherwise "nonsym").

        Returns:
            A tuple of Pearson correlation and distance-correlation values.
        """
        Eijs = self.symEijs if sym else self.Eijs
        eij_dir = self.output_dir(self.EijAnalysis, sym)
        suffix = "_sym" if sym else ""

        #plt.figure(figsize=(4.4, 3.5))
        #plt.scatter(self.d, self.Eijs, c="#E6A700", alpha=0.1, s = 10)

        x, y = self.d.numpy().reshape(-1), Eijs.numpy().reshape(-1)
        counts, xedges, yedges = np.histogram2d(x, y, bins=500)

        smoothed = gaussian_filter(
            counts, sigma=1.5, mode="constant"
        )
        rng = np.random.default_rng(42)
        idx = rng.choice(
            len(x), size=min(100_000, len(x)), replace=False
        )
        xp, yp = x[idx], y[idx]
        gx = (xp - xedges[0]) / (xedges[1] - xedges[0]) - 0.5
        gy = (yp - yedges[0]) / (yedges[1] - yedges[0]) - 0.5

        colors = map_coordinates(
            smoothed,
            [gx, gy],
            order=1,
            mode="nearest",
            prefilter=False,
        )

        # Draw sparse points first and dense points last.
        order = np.argsort(colors)

        fig, ax = plt.subplots(figsize=(4.4, 3.5))

        scatter = ax.scatter(
            xp[order],
            yp[order],
            c=colors[order],
            cmap="plasma",
            s=5,
            alpha=1,
            edgecolors="none",
            rasterized=True,
        )

        cbar = fig.colorbar(
            scatter, ax=ax,
            label="Bond Point Density"
        )
        cbar.formatter = FuncFormatter(lambda value, pos: f"{value / 1000:g}k")
        cbar.update_ticks()


        ax.set_xlabel(r"Bond Distance (Å)", fontsize=11)
        ax.set_ylabel(r'Allegro $E_{ij}$ (eV)', fontsize=11) #fontsize=12)
        #plt.colorbar(image, label="Bond Density")

        r=torch.corrcoef(torch.stack([Eijs.reshape(-1), self.d.reshape(-1)]))[0, 1].item()
        plt.plot([], [], ' ', label=f'$r$ = {r:.2f}')
        ax.legend(
            loc='best',
            frameon=True,
            framealpha=1,
            edgecolor='black',
            borderpad=0.3,
            handlelength=0,
            handletextpad=0,
            labelspacing=0,
            fontsize=10,
        )
        plt.tight_layout()
        if save_plot:
            plt.savefig(os.path.join(eij_dir, Eij_icoxx_plot_name+suffix+extension), dpi=dpi)
        plt.show()

        pd.DataFrame({"bond distance": self.d.squeeze(), "Eij": Eijs.squeeze()}).to_csv(
            os.path.join(eij_dir, f"Eij_vs_distance_data{suffix}.csv"),
            index=False,
        )

        return (
            r,
            dcor.distance_correlation(np.asarray(Eijs.squeeze().numpy().reshape(-1), dtype=np.float64),
                                      np.asarray(self.d.squeeze().numpy().reshape(-1), dtype=np.float64)),
        )
    
        # scaler = StandardScaler()
        # Eijs_scaled = scaler.fit_transform(self.Eijs)
        # d_scaled = scaler.fit_transform(self.d)
        # return (
        #     r,
        #     dcor.distance_correlation(Eijs_scaled, d_scaled),
        # )


    def plot_Eij_icoxx(
        self,
        icohp: bool = True,
        save_plot: bool = True,
        Eij_icoxx_plot_name: str = "Eij_vs_ICOHP",
        extension: str = '.png',
        dpi: float = 400,
        sym: bool = False,
    ) -> tuple[float, float]:
        """Plot Eij against ICOHP or ICOBI and return correlation metrics.

        Args:
            icohp: When True, use ICOHP; otherwise use ICOBI.
            save_plot: If True, save the figure to disk.
            Eij_icoxx_plot_name: File name used when saving the figure.
            dpi: Resolution used for saved plots.
            sym: If True, use the symmetric Eijs and save the outputs in the "sym" subfolder with a "_sym" file-name suffix (otherwise "nonsym").

        Returns:
            A tuple of Pearson correlation and distance-correlation values.
        """
        Eijs = self.symEijs if sym else self.Eijs
        eij_dir = self.output_dir(self.EijAnalysis, sym)
        suffix = "_sym" if sym else ""

        icoxxs = self.icohps if icohp else self.icobis
        xlabel = 'ICOHP (eV)' if icohp else 'ICOBI'
        color = '#DD2D2D' if icohp else "#0852F1"

        plt.figure(figsize=(4.4,3.5))
        x, y = icoxxs.numpy().reshape(-1), Eijs.numpy().reshape(-1)
        
        counts, xedges, yedges = np.histogram2d(x, y, bins=500)

        smoothed = gaussian_filter(
            counts, sigma=1.5, mode="constant"
        )

        # Display a subset to avoid drawing six million markers.
        rng = np.random.default_rng(42)
        idx = rng.choice(
            len(x), size=min(100_000, len(x)), replace=False
        )
        xp, yp = x[idx], y[idx]
        gx = (xp - xedges[0]) / (xedges[1] - xedges[0]) - 0.5
        gy = (yp - yedges[0]) / (yedges[1] - yedges[0]) - 0.5

        colors = map_coordinates(
            smoothed,
            [gx, gy],
            order=1,
            mode="nearest",
            prefilter=False,
        )

        # sparse points first and dense points last.
        order = np.argsort(colors)

        fig, ax = plt.subplots(figsize=(4.4, 3.5))
        
        scatter = ax.scatter(
            xp[order],
            yp[order],
            c=colors[order],
            cmap="plasma",
            s=5,
            alpha=1,
            edgecolors="none",
            rasterized=True,
        )

        cbar = fig.colorbar(
            scatter, ax=ax,
            label="Bond Point Density"
        )
        cbar.formatter = FuncFormatter(lambda value, pos: f"{value / 1000:g}k")
        cbar.update_ticks()
        
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(r'Allegro $E_{ij}$ (eV)', fontsize=11) #fontsize=12
        
        r=torch.corrcoef(torch.stack([Eijs.reshape(-1), icoxxs.reshape(-1)]))[0, 1].item()
        plt.plot([], [], ' ', label=f'$r$ = {r:.2f}')
        ax.legend(
            loc='best',
            frameon=True,
            framealpha=1,
            edgecolor='black',
            borderpad=0.3,
            handlelength=0,
            handletextpad=0,
            labelspacing=0, 
            fontsize=10,
        )
        plt.tight_layout()
        if save_plot:
            plt.savefig(os.path.join(eij_dir, Eij_icoxx_plot_name+suffix+extension), dpi=dpi)
        plt.show()

        label = "ICOHP" if icohp else "ICOBI"
        pd.DataFrame({'id': self.ids, xlabel: icoxxs.squeeze(), "Eij": Eijs.squeeze()}).to_csv(
            os.path.join(eij_dir, f"Eij_vs_{label.lower()}_data{suffix}.csv"),
            index=False,
        )
        dcor_icoxx = dcor.distance_correlation(np.asarray(Eijs.numpy().reshape(-1), dtype=np.float64), 
                                               np.asarray(icoxxs.numpy().reshape(-1), dtype=np.float64)) #method="mergesort")
        return (
            r,
            dcor_icoxx,
        )
        # scaler = StandardScaler()
        # Eijs_scaled = scaler.fit_transform(self.Eijs)
        # icoxxs_scaled = scaler.fit_transform(icoxxs)
        # return (
        #     r,
        #     dcor.distance_correlation(Eijs_scaled, icoxxs_scaled),
        # )


    def fit_linProb(self, icohp: bool, dpi: int, extension: str = '.png', sym: bool = False):
        """
        Train a linear model for ICOHP or ICOBI prediction.

        Args:
            icohp (bool): If True, predict ICOHP; otherwise predict ICOBI.
            dpi (int): DPI for the saved regression plot.
            sym (bool): If True, use the symmetric xij features and save the outputs in the
                "sym" subfolder with a "_sym" file-name suffix (otherwise "nonsym"). Both use the same train/test split.

        Returns:
            None. Prints MAE and R^2, saves the model, and saves the
            actual-vs-predicted plot.
        """
        lp_dir = self.output_dir(self.lp, sym)
        suffix = "_sym" if sym else ""

        mat_df = self.df.copy()
        ids = self.ids
        X = np.asarray(self.symEijFeats if sym else self.EijFeats, dtype=np.float32)
        y = self.icohps.detach().cpu().numpy().reshape(-1) if icohp else self.icobis.detach().cpu().numpy().reshape(-1)

        # Remove invalid or non-finite samples
        valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X = X[valid]
        y = y[valid]
        ids = ids[valid]

        # Build an edge-level dataframe
        edge_df = pd.DataFrame(
            {
                "id": ids,
                "target": y,
                #"xij_feat": X,
            }
        )
        # add features to edge_df
        for i in range(X.shape[1]):
            edge_df[f"feature_{i}"] = X[:, i]

        # this path saves
        split_path = os.path.join(self.lp, "material_train_test_split.csv")
        if not os.path.exists(split_path):

            mat_df["reduced_formula"] = mat_df["struc_dir"].apply(
                lambda x: Structure.from_file(x).composition.reduced_formula
            )

            splitter = GroupShuffleSplit(
                n_splits=1,
                test_size=0.2,
                random_state=42
            )

            train_idx, test_idx = next(
                splitter.split(mat_df, groups=mat_df["reduced_formula"])
            )

            train_df = mat_df.iloc[train_idx].copy()
            test_df = mat_df.iloc[test_idx].copy()

            # Verify no composition leakage
            assert set(train_df["reduced_formula"]).isdisjoint(
                set(test_df["reduced_formula"])
            )
            train_ids = mat_df["id"].iloc[train_idx].tolist()
            test_ids = mat_df["id"].iloc[test_idx].tolist()
            split_df = pd.DataFrame(
                {
                    "id": np.concatenate([train_ids, test_ids]),
                    "split": ["train"] * len(train_ids) + ["test"] * len(test_ids),
                }
            )
            print("# Train materials:", len(train_df), "# Test materials:", len(test_df))
            split_df.to_csv(split_path, index=False)
            print(f'saved "./LinearProbe/material_train_test_split.csv" split for a later Linear Probe')
            
        else:
            split_df = pd.read_csv(split_path)
            train_ids = split_df.loc[split_df["split"] == "train", "id"].to_numpy()
            test_ids = split_df.loc[split_df["split"] == "test", "id"].to_numpy()
            print(f'loaded "./LinearProbe/material_train_test_split.csv" to ensure same split')

        train_edge_df = edge_df[edge_df["id"].isin(train_ids)].copy()
        test_edge_df = edge_df[edge_df["id"].isin(test_ids)].copy()

        train_edge_df = train_edge_df.merge(
            mat_df, #[material_cols],
            on="id",
            how="left",
        )
        test_edge_df = test_edge_df.merge(
            mat_df, #[material_cols],
            on="id",
            how="left",
        )

        X_train = train_edge_df[[f"feature_{i}" for i in range(X.shape[1])]].to_numpy()
        y_train = train_edge_df["target"].to_numpy()
        X_test = test_edge_df[[f"feature_{i}" for i in range(X.shape[1])]].to_numpy()
        y_test = test_edge_df["target"].to_numpy()
        ids_test = test_edge_df["id"].to_numpy()

        #print(len(mat_df["id"].unique()), X_train.shape, y_train.shape)
        #exit()

        model = LinearRegression()
        model.fit(X_train, y_train)
        model_path = os.path.join(lp_dir, f"linear_probe_ICOHP_model{suffix}.pkl" if icohp else f"linear_probe_ICOBI_model{suffix}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        y_pred = model.predict(X_test)

        pd.DataFrame({
                        'id': ids_test,
                        'true_icohp' if icohp else 'true_icobi': y_test,
                        'pred_icohp' if icohp else 'pred_icobi': y_pred,
                      }).to_csv(os.path.join(lp_dir, f'linear_probe_ICOHP_results{suffix}.csv' if icohp else f'linear_probe_ICOBI_results{suffix}.csv'),
                                index=False,)
        
        #print("Regression coefficients:", model.coef_)
        #print("Intercept:", model.intercept_)
        print("MAE:", mean_absolute_error(y_test, y_pred))
        #print("RMSE:", mean_squared_error(y_test, y_pred) ** 0.5)
        r2 = r2_score(y_test, y_pred)
        print("R2:", r2)

        color = "#DD2D2D" if icohp else "#0852F1"
        # Predicted versus actual ICOHP
        plt.figure(figsize=(4.4, 3.5)) #(5, 4)
        plt.scatter(y_test, y_pred, c=color, alpha=0.1, s=10, rasterized=True) #label=f"R$^2$ = {r2:.3f}")
        limits = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        plt.plot(limits, limits, "k--",) #label="ideal prediction")
        plt.xlabel("Actual ICOHP (eV)" if icohp else "Actual ICOBI")
        plt.ylabel("Predicted ICOHP (eV)" if icohp else "Predicted ICOBI")
        ax = plt.gca()
        # ax.text(
        #     0.05, 0.9,
        #     f"R$^2$ = {r2:.3f}",
        #     transform=ax.transAxes,
        #     fontsize=10,
        #     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=1)
        # )
        plt.plot([], [], ' ', label=f"R$^2$ = {r2:.2f}")
        ax.legend(
            loc='best',
            frameon=True,
            framealpha=1,
            edgecolor='black',
            borderpad=0.3,
            handlelength=0,
            handletextpad=0,
            labelspacing=0, 
            fontsize=10,
        )

        #plt.legend(loc='upper left', frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(lp_dir, "linear_probe_ICOHP"+suffix+extension if icohp else "linear_probe_ICOBI"+suffix+extension), dpi=dpi)
        #plt.show()
        plt.close()


    def plot_PCAXijFeats_d_and_dcor(
        self,
        num_dcor_samples: int,
        dcor_sample_size: int,
        save_plot: bool = True,
        PCAXijFeats_dist_plot_name: str = "PCA_feature_space_distance",
        extension: str = '.png',
        dpi: float = 400,
        sym: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Plot the PCA manifold of xij features against bond distance.

        Args:
            num_dcor_samples: Number of bootstrap samples used for distance-correlation
                estimation.
            dcor_sample_size: Sample size for each bootstrap draw.
            save_plot: If True, save the figure to disk.
            PCAXijFeats_dist_plot_name: Output filename for the saved figure.
            dpi: Saved-figure resolution.
            sym: If True, use the PCA of the symmetric xij features (from
                ``PCA_symXij``) and save the outputs in the "sym" subfolder with a "_sym" file-name suffix (otherwise "nonsym").

        Returns:
            Mean and standard-deviation distance-correlation matrices for the PCA and
            distance variables.
        """
        EijFeats_pca = self.symEijFeats_pca if sym else self.EijFeats_pca
        eij_dir = self.output_dir(self.EijAnalysis, sym)
        suffix = "_sym" if sym else ""

        plt.figure(figsize=(4.4, 3.5))
        plt.scatter(
            EijFeats_pca[:, 0],
            EijFeats_pca[:, 1],
            c=self.d,
            s=5,
            rasterized=True,
            #cmap="rainbow"
            )
        plt.xlabel(r"PC1 (Allegro Edge Embeddings)", fontsize=11)
        plt.ylabel(r"PC2 (Allegro Edge Embeddings)", fontsize=11)
        cbar = plt.colorbar(label='Bond Distance (Å)')
        #nbar=len(cbar.get_xticks())
        cbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=len(cbar.ax.get_yticks())+1))
        ax=plt.gca()
        nx = len(ax.get_xticks())
        #ax.xaxis.set_major_locator(MaxNLocator(nbins=nx + 1))
        ny = len(ax.get_yticks())
        #ax.yaxis.set_major_locator(MaxNLocator(nbins=ny + 1))
        plt.tight_layout()
        if save_plot:
            plt.savefig(os.path.join(eij_dir, PCAXijFeats_dist_plot_name+suffix+extension), dpi=dpi)
        plt.show()

        pd.DataFrame(
            {
                "PCA1XijFeats": EijFeats_pca[:, 0],
                "PCA2XijFeats": EijFeats_pca[:, 1],
                "bond distance": self.d.squeeze(),
            }
        ).to_csv(os.path.join(eij_dir, f"PCA_feature_space_distance_data{suffix}.csv"), index=False)
        sets = {"PCAXijfeats": EijFeats_pca, "d": self.d.squeeze().numpy().reshape(-1)} #"d": StandardScaler().fit_transform(self.d)}  'd': self.d.squeeze().numpy()
        
        mean_mat, std_mat = evaluate_distance_correlation_matrix_bootstrap(
            sets=sets,
            num_bootstrap=num_dcor_samples,
            sample_size=dcor_sample_size,
        )
        #print(type(StandardScaler().fit_transform(self.d)), StandardScaler().fit_transform(self.d).shape, type(self.d.squeeze().numpy()), self.d.squeeze().numpy().shape)
        return mean_mat, std_mat
        #return dcor.distance_correlation(self.EijFeats_pca, StandardScaler().fit_transform(self.d))


    def plot_PCAXij_icoxx_and_dcor(
        self,
        icohp: bool,
        num_dcor_samples: int,
        dcor_sample_size: int,
        save_plot: bool = True,
        PCAXijFeats_icoxx_plot_name: str = "PCA_feature_space_ICOHP",
        extension: str = '.png',
        dpi: float = 400,
        sym: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Plot the PCA manifold of xij features against ICOHP/ICOBI values.

        Args:
            icohp: (bool): If True, colormap ICOHP; otherwise colormap ICOBI.
            num_dcor_samples: Number of bootstrap samples used for distance-correlation
                estimation.
            dcor_sample_size: Sample size for each bootstrap draw.
            save_plot: If True, save the figure to disk.
            PCAXijFeats_icoxx_plot_name: Output filename for the saved figure.
            dpi: Saved-figure resolution.
            sym: If True, use the PCA of the symmetric xij features (from
                ``PCA_symXij``) and save the outputs in the "sym" subfolder with a "_sym" file-name suffix (otherwise "nonsym").

        Returns:
            Mean and standard-deviation distance-correlation matrices for the PCA and
            distance variables.
        """
        EijFeats_pca = self.symEijFeats_pca if sym else self.EijFeats_pca
        eij_dir = self.output_dir(self.EijAnalysis, sym)
        suffix = "_sym" if sym else ""

        icoxxs = self.icohps if icohp else self.icobis
        colorBar_label = "ICOHP (eV)" if icohp else "ICOBI"

        plt.figure(figsize=(4.4, 3.5))
        plt.scatter(
            EijFeats_pca[:, 0],
            EijFeats_pca[:, 1],
            c=icoxxs,
            s=5,
            rasterized=True,
            #cmap="rainbow"
            )
        plt.xlabel(r"PC1 (Allegro Edge Embeddings)", fontsize=11)
        plt.ylabel(r"PC2 (Allegro Edge Embeddings)", fontsize=11)
        cbar = plt.colorbar(label=colorBar_label)
        #nbar=len(cbar.get_xticks())
        cbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=len(cbar.ax.get_yticks())+1))
        ax=plt.gca()
        nx = len(ax.get_xticks())
        #ax.xaxis.set_major_locator(MaxNLocator(nbins=nx + 1))
        ny = len(ax.get_yticks())
        #ax.yaxis.set_major_locator(MaxNLocator(nbins=ny + 1))
        plt.tight_layout()
        if save_plot:
            plt.savefig(os.path.join(eij_dir, PCAXijFeats_icoxx_plot_name+suffix+extension), dpi=dpi)
        plt.show()

        label = "ICOHP" if icohp else "ICOBI"
        pd.DataFrame(
            {
                "PCA1XijFeats": EijFeats_pca[:, 0],
                "PCA2XijFeats": EijFeats_pca[:, 1],
                colorBar_label: icoxxs.squeeze(),
            }
        ).to_csv(os.path.join(eij_dir, f"PCA_feature_space_{label.lower()}_data{suffix}.csv"), index=False)
        sets = {"PCAXijfeats": EijFeats_pca, colorBar_label: icoxxs.squeeze().numpy().reshape(-1)} #StandardScaler().fit_transform(icoxxs).ravel()}   
        mean_mat, std_mat = evaluate_distance_correlation_matrix_bootstrap(
            sets=sets,
            num_bootstrap=num_dcor_samples,
            sample_size=dcor_sample_size,
        )
        #print(self.EijFeats_pca.dtype, self.d.squeeze().numpy().reshape(-1).dtype)
        #print(self.EijFeats_pca.shape, self.d.squeeze().numpy().reshape(-1).shape); exit()
        #print(mean_mat, std_mat)
        #print(type(StandardScaler().fit_transform(icoxxs)), StandardScaler().fit_transform(icoxxs).shape, type(icoxxs.squeeze().numpy()), icoxxs.squeeze().numpy().shape)
        
        return mean_mat, std_mat

