"""Saved-table versions of self_interactions.ipynb's grid and scan plots.

Saved-table plots use stored knots and the rate interpolation kernels. The
separate two-level illustration integrates the requested model directly.
"""
import json
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
import numpy as np

if __package__:
    from .plot_fonts import use_roman_fonts
    from .core import mu_f
    from .cloud_sampling import (DEFAULT_QC_MAX_AGE_YR, SAMPLING, merge_samples,
                                 physical_payload, validate_offsets)
    from .cloud_qc import (
        YR_GEV_INV, PhysicalCloudQCTable, load_cloud_qc_table, cloud_qc_from_table, cloud_state_from_table,
        load_physical_cloud_qc_table, cloud_qc_physical_from_table, cloud_state_physical_from_table,
    )
else:
    from plot_fonts import use_roman_fonts
    from core import mu_f
    from cloud_sampling import (DEFAULT_QC_MAX_AGE_YR, SAMPLING, merge_samples,
                                physical_payload, validate_offsets)
    from cloud_qc import (
        YR_GEV_INV, PhysicalCloudQCTable, load_cloud_qc_table, cloud_qc_from_table, cloud_state_from_table,
        load_physical_cloud_qc_table, cloud_qc_physical_from_table, cloud_state_physical_from_table,
    )


def _read_blocks(archive, key, shape, starts, counts):
    """Stream ordered row ranges from one C-contiguous production NPZ member."""
    blocks = []
    with archive.open(key + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        header = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}.get(version)
        if header is None:
            raise ValueError(f'Unsupported array header for {key}')
        actual, fortran, dtype = header(stream)
        if actual != shape or fortran or dtype.kind != 'f' or dtype.itemsize != 8:
            raise ValueError(f'Unexpected production array layout for {key}')
        start = stream.tell()
        stride = dtype.itemsize * int(np.prod(shape[1:]))
        if archive.getinfo(key + '.npy').file_size != start + stride * int(shape[0]):
            raise ValueError(f'Inconsistent byte count for {key}')
        for row, count in zip(starts, counts):
            if count:
                stream.seek(start + stride * int(row))
            raw = stream.read(stride * int(count))
            blocks.append(np.frombuffer(raw, dtype=dtype).reshape((count,) + shape[1:]))
    return blocks


def _scan_points(axes, nscan):
    """Vary one coordinate at a time about the log or linear midpoint."""
    center = [np.sqrt(x[0]*x[-1]) for x in axes[:2]] + [np.mean(axes[2][[0, -1]])]
    for k in (1, 0, 2):
        space = np.linspace if k == 2 else np.geomspace
        points = np.tile(center, (nscan, 1))
        points[:, k] = space(axes[k][0], axes[k][-1], nscan)
        yield points


class SavedCloudTable:
    r"""Read saved $(\varepsilon_{211},\varepsilon_{322},\chi,\alpha)$ at $\tau=\mu t$.

    The plots derive $q_{c,s}=\alpha_i^2\varepsilon_s/\alpha(t)$ for the
    physical display, following Khalaf et al. (arXiv:2609.12052), Eq. (S5).

    With selective=True a refined grid retains only the requested rows.
    Batch requests with prefetch_plots to decompress each member once.
    """
    def __init__(self,filename,*,selective=False):
        self.path=Path(filename).expanduser().resolve()
        self._generation = self._file_generation()
        self._samples = {}
        with np.load(self.path,allow_pickle=False) as data:
            if 'incomplete' in data.files and bool(data['incomplete']):
                raise ValueError('Finish and pack all cloud shards before plotting')
            self.model = str(data['cloud_model']) if 'cloud_model' in data.files else 'archived'
            self.version = int(data['cloud_model_version']) if 'cloud_model_version' in data.files else None
            self.eps_convention = str(data['eps_convention']) if 'eps_convention' in data.files else None
            self.scan_convention = 'physical' if self.eps_convention else 'legacy'
            self.parameters=data['parameter_table']
            self.tau=data['mu_times']
            self.selective = selective and 'extra' in data.files
            self.cutoffs = data['case_tau_max'] if 'case_tau_max' in data.files else None
            self.extra = None
            if 'extra' in data.files:
                self.offsets=data['extra_offsets']
                if not self.selective:
                    self.extra = data['extra']
                    validate_offsets(self.offsets,self.extra,len(self.parameters))
            self.results=None if self.selective else data['results']
            self.columns=data['result_columns'].tolist()
            if self.selective and 'valid_cases' not in data.files:
                raise ValueError('Missing validity mask for refined grid')
            self.valid=(data['valid_cases'].astype(bool) if 'valid_cases' in data.files
                else np.any(np.isfinite(self.results),axis=(1,2)))
            self.mass=float(data['Mbh_initial_reference'])
            self.time_range=data['t_range_yr'] if 't_range_yr' in data.files else None
            self.stopped=(data['physical_limit_reached'].astype(bool)
                if 'physical_limit_reached' in data.files else np.zeros(len(self.parameters),bool))
            self.manifest=json.loads(str(data['manifest_json'])) if 'manifest_json' in data.files else {}
        if self.parameters.ndim!=2 or self.parameters.shape[1]!=3:
            raise ValueError('parameter_table must have columns alpha_initial, f_GeV, chi_initial')
        if self.selective:
            n = len(self.parameters)
            if (self.manifest.get('sampling') != SAMPLING or self.valid.shape != (n,)
                    or not self.valid.all() or self.columns != SAMPLING['columns'][1:]
                    or self.eps_convention not in ('initial_mass', 'N/(G*M_initial^2)')
                    or self.cutoffs is None or self.cutoffs.shape != (n,)
                    or not np.isfinite(self.cutoffs).all() or np.any(self.cutoffs <= 0)
                    or self.offsets.dtype.kind != 'i' or self.offsets.shape != (n+1,)
                    or self.offsets[0] != 0 or np.any(self.offsets[1:] < self.offsets[:-1])):
                raise ValueError('Expected complete, supported refined trajectories')
        elif self.results.shape!=(len(self.parameters),len(self.tau),len(self.columns)):
            raise ValueError('Inconsistent result tensor shape')
        if (not len(self.parameters) or not np.isfinite(self.tau).all()
                or np.any(self.tau<=0) or np.any(np.diff(self.tau)<=0)):
            raise ValueError('Empty grid or invalid time axis')
        for column in ('eps211','eps322','a_st','alpha'):
            if column not in self.columns:raise ValueError(f'Missing result column: {column}')
        self.axes=[np.unique(self.parameters[:,i]) for i in range(3)]
        self.rows={tuple(row):i for i,row in enumerate(self.parameters)}
        if len(self.rows)!=len(self.parameters) or np.prod(list(map(len,self.axes)))!=len(self.rows):
            raise ValueError('Expected a complete Cartesian parameter table without duplicate rows')
        self._reader=None

    def summary(self):
        r"""Return table provenance, dimensions, validity counts, and memory use.

        The reference BH mass is in Msun and results_memory_GiB describes the
        loaded numerical results, not the compressed file size."""
        size = (sum(r.nbytes + e.nbytes for r, e in self._samples.values()) if self.selective
                else self.results.nbytes + (0 if self.extra is None else self.extra.nbytes))
        return dict(file=str(self.path),model=self.model,version=self.version,scan_convention=self.scan_convention,
            cases=len(self.parameters),time_samples=len(self.tau),
            extra_samples=int(self.offsets[-1]) if hasattr(self, 'offsets') else 0,
            loaded_rows=len(self._samples) if self.selective else len(self.parameters),
            grid_shape=tuple(map(len,self.axes)),valid=int(self.valid.sum()),
            failed=int((~self.valid).sum()),physical_stops=int(self.stopped.sum()),
            reference_mass_msun=self.mass,results_memory_GiB=size/1024**3)

    def _file_generation(self):
        """Detect replacement or edits between incremental reads."""
        stat = self.path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def _prefetch(self, rows):
        """Read missing rows in increasing file order to avoid restarting DEFLATE."""
        if not self.selective:
            return
        ids = np.array(sorted(set(rows).difference(self._samples)), dtype=np.intp)
        if not len(ids):
            return
        if ids[0] < 0 or ids[-1] >= len(self.parameters):
            raise IndexError('Cloud row outside the saved table')
        if self._file_generation() != self._generation:
            raise ValueError('Cloud table changed on disk. Reopen it before plotting.')
        with ZipFile(self.path) as archive:
            base = _read_blocks(archive, 'results', (len(self.parameters), len(self.tau), 4),
                                ids, np.ones_like(ids))
            starts = self.offsets[ids]
            extra = _read_blocks(archive, 'extra', (self.offsets[-1], 5), starts,
                                 self.offsets[ids+1] - starts)
        self._samples.update((i, (r[0], e)) for i, r, e in zip(ids, base, extra))

    def panel_axes(self, nsamples):
        """Keep the paper panel coordinates when the production axes are refined."""
        if nsamples < 1:
            raise ValueError('nsamples must be positive')
        if __package__:
            from .cloud_grid import production_axes
        else:
            from cloud_grid import production_axes
        alpha, _, chi = self.axes
        old_alpha, _, old_chi = production_axes('historical')
        a = alpha[np.abs(alpha[:, None] - old_alpha).argmin(axis=0)]
        c = chi[np.abs(chi[:, None] - old_chi).argmin(axis=0)]
        if np.allclose(a, old_alpha, rtol=1e-12, atol=0) and np.allclose(c, old_chi, rtol=1e-12, atol=0):
            alpha, desc_chi = a, c
        else:
            desc_chi = chi[::-1]
        lo = 8 if len(alpha) > 8 else 0
        hi = len(desc_chi)-6 if len(desc_chi) >= 8 else len(desc_chi)-1
        return (alpha[np.rint(np.linspace(lo, len(alpha)-1, min(nsamples, len(alpha)-lo))).astype(int)],
                desc_chi[np.rint(np.linspace(0, hi, min(nsamples, hi+1))).astype(int)])

    def _cell(self, point):
        """Return the sorted eight corners in rate-reader order."""
        axes = []
        for axis, value in zip(self.axes, point):
            if len(axis) < 2 or not axis[0] <= value <= axis[-1]:
                raise ValueError('No interpolation cell for the requested point')
            i = min(np.searchsorted(axis, value, side='right')-1, len(axis)-2)
            axes.append(axis[i:i+2])
        return axes, tuple(self.rows[p] for p in product(*axes))

    def prefetch_plots(self, *, nsamples=None, case=None, nscan=None):
        """Collect the grid, nearest case and interpolation corners in a single pass."""
        if not self.selective:
            return
        rows = set()
        if nsamples is not None:
            alpha, chi = self.panel_axes(nsamples)
            rows.update(self.rows[p] for p in product(alpha, self.axes[1], chi))
        if case is not None:
            rows.add(self.nearest_row(*case))
        if nscan is not None:
            for points in _scan_points(self.axes, nscan):
                for point in points:
                    rows.update(self._cell(point)[1])
        self._prefetch(rows)

    def _cell_reader(self, point):
        """Build the rate reader on the enclosing cell with all its irregular knots."""
        axes, ids = self._cell(point)
        if self._reader is None or self._reader[0] != ids:
            self._prefetch(ids)
            results, extra = zip(*(self._samples[i] for i in ids))
            offsets = np.r_[0, np.cumsum([len(e) for e in extra])]
            idx = np.array(ids)
            floor = 1e-30
            clock, grids = physical_payload(self.tau, self.parameters[idx], np.stack(results),
                np.concatenate(extra), offsets, np.arange(len(ids)), self.cutoffs[idx],
                floor, self.model, self.mass)
            self._reader = (ids, PhysicalCloudQCTable(np.log(axes[0]), np.log(axes[1]),
                axes[2], clock, grids[0], grids[1], self.mass, floor, 'initial_mass',
                0, self.path, grids[2], grids[3]))
        return self._reader[1]

    def nearest_row(self,alpha_initial,f_GeV,chi_initial):
        r"""Return the nearest saved row without extrapolating beyond the grid.

        Args:
            alpha_initial: Initial gravitational coupling, dimensionless.
            f_GeV: Self-interaction scale in GeV, compared in log space.
            chi_initial: Initial dimensionless BH spin, compared linearly.

        Returns:
            int: Row index, using log distance also for alpha_initial.

        Raises:
            ValueError: A target is nonfinite or outside an axis range."""
        target=(alpha_initial,f_GeV,chi_initial)
        values=[]
        for axis,value,logarithmic in zip(self.axes,target,(True,True,False)):
            if not np.isfinite(value) or not axis[0]<=value<=axis[-1]:
                raise ValueError(f'Requested parameter {value} outside saved bounds [{axis[0]}, {axis[-1]}]')
            distance=abs(np.log(axis)-np.log(value)) if logarithmic else abs(axis-value)
            values.append(float(axis[np.argmin(distance)]))
        return self.rows[tuple(values)]

    def curve(self,row,*,mu_eV=None,qc_convention='physical'):
        r"""Read a saved trajectory at $t_{\rm[yr]}=\tau/(10^{-9}\mu_{\rm[eV]}Y)$,
        where $Y=4.79428\times10^{31}\,\mathrm{GeV}^{-1}\,\mathrm{yr}^{-1}$.

        For $\varepsilon_s=N_s/(GM_i^2)$, the physical option uses
        $q_{c,s}=\alpha_i^2\varepsilon_s/\alpha(t)$ from Khalaf et al.
        (arXiv:2609.12052), Eq. (S5); the legacy option sets $\alpha(t)=\alpha_i$
        in that conversion. A fixed $\mu$ rescales time using the saved seed.
        Failed or stopped samples remain NaN, as do samples with negative
        mode fractions or a total greater than $0.1(1+10^{-7})$.
        """
        if qc_convention not in ('physical','legacy'):raise ValueError('Unknown qc convention')
        alpha,f,chi=self.parameters[row]
        mu=mu_f(alpha,self.mass) if mu_eV is None else float(mu_eV)
        if not np.isfinite(mu) or mu<=0:raise ValueError('mu_eV must be positive')
        tau=self.tau
        if self.selective:
            self._prefetch([row])
            case, extra = self._samples[row]
        else:
            case = self.results[row]
            extra = None if self.extra is None else self.extra[self.offsets[row]:self.offsets[row+1]]
        if extra is not None:
            t, curves=merge_samples(tau,case[None],extra[None])
            finite=np.isfinite(t[0])
            tau,case=t[0,finite],curves[0,finite]
        now_alpha=case[:,self.columns.index('alpha')]
        factor = alpha
        if qc_convention == 'physical':
            if self.eps_convention in ('current_mass', 'N/(G*M(t)^2)'):
                factor = now_alpha
            else:
                factor = alpha**2 / np.where(now_alpha > 0, now_alpha, np.nan)
        q211=factor*case[:,self.columns.index('eps211')]
        q322=factor*case[:,self.columns.index('eps322')]
        usable=(self.valid[row]&np.isfinite(q211)&np.isfinite(q322)
            &(q211>=0)&(q322>=0)&(q211+q322<=.1*(1+1e-7)))
        if self.cutoffs is not None:
            usable &= tau <= self.cutoffs[row]
        return dict(time_years=tau/(mu*1e-9*YR_GEV_INV),
            qc211=np.where(usable,q211,np.nan),qc322=np.where(usable,q322,np.nan),
            alpha=np.where(usable,now_alpha,np.nan),
            chi=np.where(usable,case[:,self.columns.index('a_st')],np.nan),
            parameters=(alpha,f,chi),valid=bool(self.valid[row]),physical_stop=bool(self.stopped[row]))

    def interpolated(self,times,alpha_initial,f_GeV,chi_initial,*,mu_eV=None,
                     qc_convention=None,effective_time_points=None):
        r"""Interpolate $(q_{c,211},q_{c,322},\alpha/\alpha_i,\chi)$ for saved ages.

        For tagged runs use the rate reader's physical $q_{c,s}=\mu N_s/M(t)$
        from Khalaf et al. (arXiv:2609.12052), Eq. (S5), retaining stopped tails.
        Archived untagged inputs use the initial SR gate and growth-time warp
        based on Eq. (S3). Their optional physical display multiplies the
        fixed-mass proxy $\alpha_i\varepsilon_s$ by $\alpha_i/\alpha(t)$.
        """
        if qc_convention is None:
            qc_convention = self.scan_convention
        if qc_convention not in ('physical','legacy'):raise ValueError('Unknown qc convention')
        for axis,value in zip(self.axes,(alpha_initial,f_GeV,chi_initial)):
            if not np.isfinite(value) or not axis[0]<=value<=axis[-1]:
                raise ValueError('Query outside saved parameter bounds')
        times=np.atleast_1d(np.asarray(times,float))
        if times.ndim!=1 or not len(times) or np.any(~np.isfinite(times)) or np.any(times<=0):
            raise ValueError('Times must be a positive finite vector')
        mu=mu_f(alpha_initial,self.mass) if mu_eV is None else float(mu_eV)
        if not np.isfinite(mu) or mu<=0:raise ValueError('mu_eV must be positive')
        tau=times*mu*1e-9*YR_GEV_INV
        if np.any(tau<self.tau[0]) or np.any(tau>self.tau[-1]):
            raise ValueError('Query outside saved time bounds')
        if mu_eV is None and self.time_range is not None and np.any(times>self.time_range[1]):
            raise ValueError('Query beyond per-case physical time cutoff')
        if self.eps_convention:
            if qc_convention != 'physical':
                raise ValueError('Tagged cloud tables use the physical scan convention')
            if self.selective:
                reader = self._cell_reader((alpha_initial, f_GeV, chi_initial))
            else:
                if self._reader is None:
                    self._reader = (None, load_physical_cloud_qc_table(self.path, fill_failed=False))
                reader = self._reader[1]
            payload = reader.as_numba_tuple()
            values = np.full((4, len(times)), np.nan)
            for j, t in enumerate(times):
                point = (t, mu, alpha_initial, f_GeV, chi_initial)
                a, chi, ok = cloud_state_physical_from_table(
                    *point, *payload[:4], reader.mass_ratio_grid, reader.chi_grid)
                if not ok:
                    continue
                values[2:, j] = a/alpha_initial, chi
                for i, mode in enumerate((211, 322)):
                    q, valid = cloud_qc_physical_from_table(*point, mode, *payload)
                    if valid:
                        values[i, j] = q
            return values
        if self._reader is None or self._reader[0]!=effective_time_points:
            self._reader=(effective_time_points,load_cloud_qc_table(self.path,
                effective_time_points=effective_time_points))
        reader=self._reader[1];payload=reader.as_numba_tuple()
        values=np.empty((4,len(times)))
        for j,t in enumerate(times):
            a,chi,ok=cloud_state_from_table(t,mu,alpha_initial,f_GeV,chi_initial,
                *payload[:3],*payload[8:])
            values[2,j]=a/alpha_initial if ok else np.nan
            values[3,j]=chi if ok else np.nan
            for i,m in enumerate((1,2)):
                q=cloud_qc_from_table(t,mu,alpha_initial,f_GeV,chi_initial,m,*payload[:8])
                values[i,j]=(q if qc_convention=='legacy' else q*alpha_initial/a) if ok else np.nan
        return values


def plot_grid(table, *, nsamples=6, mu_eV=None, dominant_only=True,
              qc_convention='physical', ylim=(1e-6, .1), xlim=None,
              title=None):
    r"""Plot saved cloud fractions over $(\alpha_i,\chi_i,f)$ using the notebook layout.

    The default physical fraction is $q_{c,s}=\alpha_i^2\varepsilon_s/\alpha(t)$
    from Khalaf et al. (arXiv:2609.12052), Eq. (S5). The dominance option
    shows $\max(q_{c,211},q_{c,322})$, as in Fig. S2. Only samples with
    $q_{c,211}+q_{c,322}\le0.1$ are displayed. A fixed $\mu$ rescales age.
    """
    if __package__:
        from .style import set_xlogticks, set_ylogticks, PowerTen
    else:
        from style import set_xlogticks, set_ylogticks, PowerTen

    ac, cc = table.panel_axes(nsamples)
    table.prefetch_plots(nsamples=nsamples)
    if xlim is None:
        upper = DEFAULT_QC_MAX_AGE_YR
        if table.time_range is not None and mu_eV is None:
            upper = min(upper, table.time_range[1])
        xlim = (min(1., upper / 10.), upper)
    f_axis = table.axes[1]
    norm = (LogNorm(f_axis[0], f_axis[-1]) if len(f_axis) > 1
            else LogNorm(f_axis[0]/2, f_axis[0]*2))
    cmap = plt.get_cmap('viridis')
    f_values = f_axis[::-1]
    widths = np.linspace(2.6, .65, len(f_values))
    fig, axes = plt.subplots(len(cc), len(ac),
        figsize=(3*len(ac), 2.4*len(cc)+1.8), squeeze=False,
        sharex=True, sharey=True, gridspec_kw={'hspace': .15, 'wspace': .08})
    skipped = 0
    for row, chi in enumerate(cc):
        for col, alpha in enumerate(ac):
            ax = axes[row, col]
            for f, width in zip(f_values, widths):
                index = table.rows[(alpha, f, chi)]
                if not table.valid[index]:
                    skipped += 1
                    continue
                curve = table.curve(index, mu_eV=mu_eV, qc_convention=qc_convention)
                q1, q2 = curve['qc211'], curve['qc322']
                # Match the original display cutoff exactly (no tolerance).
                physical = np.isfinite(q1) & np.isfinite(q2) & (q1 + q2 <= .1)
                q1, q2 = np.where(physical, q1, np.nan), np.where(physical, q2, np.nan)
                if dominant_only:
                    q1, q2 = np.where(q1 >= q2, q1, np.nan), np.where(q2 > q1, q2, np.nan)
                ax.loglog(curve['time_years'], q1, color=cmap(norm(f)), lw=width, alpha=.85)
                ax.loglog(curve['time_years'], q2, '--', color=cmap(norm(f)), lw=width, alpha=.85)
            set_xlogticks(ax, np.log10(xlim[0]), np.log10(xlim[1]), 3)
            set_ylogticks(ax, np.log10(ylim[0]), np.log10(ylim[1]), 2)
            # Matplotlib can expand limits when placing ticks. Keep the exact age cutoff.
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_facecolor((.985, .985, .99))
            ax.fill_betweenx([1e-12, 1], 1e8, 1e10, color='gray', alpha=.3)
            ax.fill_betweenx([1e-12, 1], 1e6, 1e8, color='gray', alpha=.1)
            if row == 0:
                ax.set_title(rf'$\alpha_{{\rm i}}={alpha:.3g}$', fontsize=20)
            if col == 0:
                ax.set_ylabel(rf'$\chi_{{\rm i}}={chi:.3g}$'+'\n'+r'$q_{\rm c}$', fontsize=20)
            if row == len(cc)-1:
                ax.set_xlabel(r'$t\,[\mathrm{yr}]$', fontsize=20)
    handles = [Line2D([0], [0], color='.2', lw=2, ls='-', label=r'$q_{\rm c}^{211}$'),
               Line2D([0], [0], color='.2', lw=2, ls='--', label=r'$q_{\rm c}^{322}$')]
    fig.legend(handles=handles, loc='center', ncol=1,
               frameon=False, fontsize=21, bbox_to_anchor=(.84, .95))
    colorax = fig.add_axes([.30, .93, .40, .012])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    colorbar = fig.colorbar(sm, cax=colorax, orientation='horizontal')
    colorbar.set_label(r'$f\,[\mathrm{GeV}]$', fontsize=20, labelpad=5)
    colorbar.ax.xaxis.set_label_position('top')
    colorbar.ax.tick_params(labelsize=20)
    if title is None:
        title = ('Cloud evolution for '+r'$\mu=$'+PowerTen(mu_eV)+r'$\,\mathrm{eV}$'
                 if mu_eV is not None else
                 rf'Cloud evolution at reference mass ${table.mass:g}\,M_\odot$')
    fig.suptitle(title, fontsize=26, y=1.01)
    fig.subplots_adjust(left=.08, right=.99, bottom=.06, top=.89)
    return fig, axes, dict(alpha_samples=ac, chi_samples=cc, skipped_failed_curves=skipped)


def plot_case(table,alpha_initial,f_GeV,chi_initial,*,qc_convention='physical'):
    r"""Plot $(q_{c,211},q_{c,322},\alpha/\alpha_i,\chi)$ for the nearest saved row.

    The physical cloud fraction follows Khalaf et al. (arXiv:2609.12052),
    Eq. (S5), and the state corresponds to the trajectory stored in the file.
    """
    row=table.nearest_row(alpha_initial,f_GeV,chi_initial)
    curve=table.curve(row,qc_convention=qc_convention)
    if not curve['valid']:raise ValueError('Selected saved trajectory failed; choose another row')
    alpha,f,chi=curve['parameters']
    use_roman_fonts()
    fig,axes=plt.subplots(3,1,figsize=(8,7),sharex=True,layout='constrained')
    for mode in ('211','322'):
        q=curve['qc'+mode]
        axes[0].loglog(curve['time_years'],np.where(q>0,q,np.nan),label=mode)
    axes[0].set(ylabel=r'$q_c$',ylim=(1e-12,.1));axes[0].legend()
    axes[1].semilogx(curve['time_years'],curve['alpha']/alpha);axes[1].set_ylabel(r'$\alpha(t)/\alpha_i$')
    axes[2].semilogx(curve['time_years'],curve['chi']);axes[2].set(xlabel='Time [yr]',ylabel=r'$\chi$')
    for ax in axes:ax.grid(alpha=.2)
    model = table.model + (f' v{table.version}' if table.version is not None else '')
    fig.suptitle(rf'{model.capitalize()}, $\alpha_i={alpha:.5g}$, '
                 rf'$f={f/10**int(np.log10(f)):.3g}\times10^{{{int(np.log10(f))}}}\,\mathrm{{GeV}}$, '
                 rf'$\chi_i={chi:.5g}$, {qc_convention} $q_c$')
    return fig,axes,curve


def plot_interpolated_scans(table,*,nscan=8,times=None,qc_convention=None,effective_time_points=None):
    r"""Plot $(q_{c,211},q_{c,322},\alpha/\alpha_i,\chi)$ along one-parameter scans.

    Tagged tables use the physical fraction from Khalaf et al.
    (arXiv:2609.12052), Eq. (S5). Untagged tables default to the archived
    growth alignment based on Eq. (S3) and fixed-mass proxy.
    """
    if qc_convention is None:
        qc_convention = table.scan_convention
    if nscan<2:raise ValueError('nscan must be at least two')
    if any(len(axis)<2 for axis in table.axes):raise ValueError('Interpolation scans require two samples on each parameter axis')
    times=np.geomspace(1e6,1e10,300) if times is None else np.asarray(times,float)
    table.prefetch_plots(nscan=nscan)
    scans = _scan_points(table.axes, nscan)
    use_roman_fonts()
    fig,axes=plt.subplots(4,3,figsize=(14,10),sharex=True,layout='constrained')
    for col,(parameter,label) in enumerate(((1,'f [GeV]'),(0,'alpha initial'),(2,'chi initial'))):
        axis=table.axes[parameter]
        norm=(LogNorm(axis[0],axis[-1]) if parameter!=2 else Normalize(axis[0],axis[-1]))
        for point in next(scans):
            value = point[parameter]
            curves=table.interpolated(times,*point,qc_convention=qc_convention,effective_time_points=effective_time_points)
            for row in range(4):
                y=curves[row] if row>=2 else np.where(curves[row]>0,curves[row],np.nan)
                axes[row,col].semilogx(times,y,color=plt.cm.viridis(norm(value)))
        for row in range(2):axes[row,col].set(yscale='log',ylim=(1e-12,.1))
        for ax in axes[:,col]:ax.grid(alpha=.2)
        axes[0,col].set_title('Scan '+label);axes[-1,col].set_xlabel('Time [yr]')
        fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='viridis'),ax=list(axes[:,col]),label=label)
    for ax,label in zip(axes[:,0],(r'$q_c^{211}$',r'$q_c^{322}$',r'$\alpha(t)/\alpha_i$',r'$\chi$')):ax.set_ylabel(label)
    model = table.model + (f' v{table.version}' if table.version is not None else '')
    fig.suptitle(rf'{model.capitalize()} rate interpolation, {qc_convention} $q_c$')
    return fig,axes


def plot_two_level_evolution(*, alpha_initial=0.1, chi_initial=0.998,
                             mass_initial_msun=20.0, f_values=(1e19, 5e17, 1e16, 1e15),
                             model='legacy'):
    r"""Plot the 211 and 322 trajectories using
    $q_{c,s}=\alpha_i^2\varepsilon_s/\alpha(t)$, $\alpha(t)/\alpha_i$ and $\chi(t)$.

    Legacy v2 uses the verified mass and spin balance from the grid solver.
    Legacy and historical runs start at $\varepsilon_{211}=\varepsilon_{322}=e^{-100}$
    and adapt Khalaf et al. (arXiv:2609.12052), Eqs. (S4a–d).
    The displayed cloud fraction is Eq. (S5). Set model='historical' for
    the draft equations and original numerical settings.

    With model='corrected', evolve all 33 levels at the requested mass
    and display only 211 and 322. Each starts at one quantum,
    $\varepsilon_s=1/(G M_i^2)$. See Foster and Rodd (arXiv:2611.18833),
    Eqs. (S51)–(S54), and the finite-f prescription in solve_cloud.
    """
    if __package__:
        from .cloud_evolution import corrected_solver_method, solve_cloud_cached, solve_draft_two_level
        from .cloud_grid_legacy import solve_parameter_table
        from .style import set_xlogticks, set_ylogticks, set_ylinticks, PowerTen
    else:
        from cloud_evolution import corrected_solver_method, solve_cloud_cached, solve_draft_two_level
        from cloud_grid_legacy import solve_parameter_table
        from style import set_xlogticks, set_ylogticks, set_ylinticks, PowerTen

    mu = mu_f(alpha_initial, mass_initial_msun)
    scale = mu * 1e-9 * YR_GEV_INV
    reports = []
    if model == 'legacy':
        times = np.geomspace(.01, DEFAULT_QC_MAX_AGE_YR, 4096)
        cases = [[alpha_initial, f, chi_initial] for f in f_values]
        curves, details = solve_parameter_table(cases, scale*times, model='legacy',
            Mbh_initial_reference=mass_initial_msun, t_max_yr=DEFAULT_QC_MAX_AGE_YR,
            max_step=.08, return_diagnostics=True, progress=False, extended_work=True)
        for i, f in enumerate(f_values):
            if not details['valid_case'][i]:
                raise RuntimeError(f"Two-level solve failed for f={f}: {details['message'][i]}")
            reports.append(dict(f_GeV=f, backend=details['backend'][i],
                                stop_reason=details['stop_reason'][i]))
    elif model == 'corrected':
        times = np.geomspace(.01, DEFAULT_QC_MAX_AGE_YR, 4096)
        curves = []
        for f in f_values:
            result = solve_cloud_cached(alpha_initial=alpha_initial, chi_initial=chi_initial,
                                        mass_initial_msun=mass_initial_msun, f_GeV=f, t_years=times)
            labels = result['levels'].tolist()
            eps211, eps322 = result['occupation'][[labels.index('211'), labels.index('322')]]
            curves.append(np.column_stack((eps211, eps322, result['chi'], result['alpha'])))
            reports.append(dict(f_GeV=f, backend=corrected_solver_method(alpha_initial, f),
                                stop_reason=result['stop_reason'], valid_output_count=result['valid_output_count'],
                                cache_hit=result['cache_hit']))
    elif model == 'historical':
        log_times = np.linspace(np.log(.01*scale), np.log(DEFAULT_QC_MAX_AGE_YR*scale), 1024)
        times = np.exp(log_times)/scale
        initial = [-100., -100., np.log(alpha_initial), np.log(chi_initial)]
        curves = []
        for f in f_values:
            values, info = solve_draft_two_level(initial, log_times, f,
                method='LSODA' if f >= 5e17 else 'Radau', max_step=.01)
            if info['message'] != 'Integration successful.':
                raise RuntimeError(f"Draft two-level solve failed for f={f}: {info}")
            reports.append(dict(f_GeV=f, **info))
            curves.append(np.exp(values[:, [0, 1, 3, 2]]))
    else:
        raise ValueError('Choose legacy, corrected or historical evolution')
    fig, axes = plt.subplots(3, 1, figsize=(8, 5), sharex=True,
                            gridspec_kw={'height_ratios': [1, .6, .6], 'hspace': .15})
    colors = plt.cm.viridis_r(np.linspace(.1, 1, len(f_values)))
    for i, (f, color) in enumerate(zip(f_values, colors)):
        eps1, eps2, chi, alpha = curves[i].T
        lw = max(.8, 3 - i / 1.5)
        axes[0].loglog(times, eps1 * alpha_initial**2 / alpha, color=color,
                       lw=lw, label=r'$f=$' + PowerTen(f) + r'$\ {\rm GeV}$')
        axes[0].loglog(times, eps2 * alpha_initial**2 / alpha, '--', color=color, lw=lw)
        axes[1].semilogx(times, alpha / alpha_initial, color=color, lw=lw)
        axes[2].semilogx(times, chi, color=color, lw=lw)
    axes[0].plot([], [], color='k', label=r'$q_c^{211}$')
    axes[0].plot([], [], '--', color='k', label=r'$q_c^{322}$')
    axes[0].legend(fontsize=8, loc='upper left', frameon=False)
    set_ylogticks(axes[0], -7, 1, 2)
    for ax in axes:
        set_xlogticks(ax, -2, np.log10(DEFAULT_QC_MAX_AGE_YR), 2)
    axes[2].set_ylim(0, 1.1)
    set_ylinticks(axes[2], .3, .05)
    set_ylinticks(axes[1], .05, .01)
    axes[0].set_ylabel(r'$q_{\rm c}$', fontsize=24)
    axes[1].set_ylabel(r'$\alpha/\alpha_{\rm i}$', fontsize=24)
    axes[2].set_ylabel(r'$\chi$', fontsize=24)
    axes[2].set_xlabel(r'$t$ [yr]', fontsize=24)
    axes[0].set_title(r'$\mu=$' + PowerTen(mu) + r'$\ {\rm eV}$, '
                      rf'$M_i={mass_initial_msun:g}M_\odot$, '
                      rf'$\alpha_i={alpha_initial:g}$', fontsize=18)
    fig.subplots_adjust(left=.14, right=.98, bottom=.14, top=.9)
    return fig, axes, reports


def plot_draft_two_level_evolution(*, alpha_initial=0.1, chi_initial=0.998,
                                   mass_initial_msun=20.0,
                                   f_values=(1e19, 5e17, 1e16, 1e15)):
    r"""Reproduce the draft with $q_{c,s}=\alpha_i^2\varepsilon_s/\alpha(t)$.

    The historical ODE adapts Khalaf et al. (arXiv:2609.12052), Eqs. (S4a–d).
    The displayed fraction follows Eq. (S5).
    """
    return plot_two_level_evolution(alpha_initial=alpha_initial, chi_initial=chi_initial,
        mass_initial_msun=mass_initial_msun, f_values=f_values, model='historical')
