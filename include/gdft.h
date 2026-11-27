#pragma once
/* Unified public C interface for libgdft: one header per module under gdft/. */
#include <stddef.h>
#include <stdint.h>

#include "gdft_drv.h"
#include "gdft/gdft_analysis.h"
#include "gdft/gdft_basis.h"
#include "gdft/gdft_chem.h"
#include "gdft/gdft_excited.h"
#include "gdft/gdft_geom.h"
#include "gdft/gdft_becke.h"
#include "gdft/gdft_contract.h"
#include "gdft/gdft_fit.h"
#include "gdft/gdft_gbs.h"
#include "gdft/gdft_dfhess.h"
#include "gdft/gdft_ecp.h"
#include "gdft/gdft_fmm.h"
#include "gdft/gdft_shells.h"
#include "gdft/gdft_x2c.h"
#include "gdft/gdft_nddo.h"
#include "gdft/gdft_pcm.h"
#include "gdft/gdft_pg.h"
#include "gdft/gdft_runtime.h"
#include "gdft/gdft_scf.h"
#include "gdft/gdft_xc.h"
#include "gdft/gdft_trc.h"
