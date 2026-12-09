"""lerobot-train with our custom policies (act_aux, act_gw) registered.

usage: same arguments as lerobot-train, e.g. --policy.type=act_aux --policy.aux_weight=1.0
"""

import lerobot.processor.converters as conv
from lerobot.scripts import lerobot_train

import act_aux  # noqa: F401  registers act_aux
import act_gw  # noqa: F401  registers act_gw
from act_aux.configuration_act_aux import AUX_KEYS

# the batch->transition conversion drops non-observation keys, so keep the position targets
_orig_extract = conv._extract_complementary_data


def _extract_with_aux(batch):
    data = _orig_extract(batch)
    data.update({k: batch[k] for k in AUX_KEYS if k in batch})
    return data


conv._extract_complementary_data = _extract_with_aux

if __name__ == "__main__":
    lerobot_train.main()
