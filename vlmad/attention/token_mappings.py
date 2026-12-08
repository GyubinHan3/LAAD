#!/usr/bin/env python3
"""Token ID mappings for different anomaly detection datasets."""

from typing import Dict, List


# MVTec AD dataset token mappings
MVTEC_TOKEN_IDS = {
    'bottle': {
        'Good': [15571],
        'Broken_Large': [77755, 62, 35353],
        'Broken_Small': [77755, 62, 26257],
        'Contamination': [21564, 27303]
    },
    'cable': {
        'Good': [15571],
        'Bent_Wire': [33, 306, 62, 90382],
        'Swap': [50279],
        'Combined': [82946],
        'Cut_Inner_Insulation': [26028, 62, 97216, 62, 15841, 2707],
        'Cut_Outer_Insulation': [26028, 62, 56569, 62, 15841, 2707],
        'Missing_Cable': [26388, 62, 34, 655],
        'Missing_Wire': [26388, 62, 90382],
        'Poke_Insulation': [47, 4802, 62, 15841, 2707]
    },
    'capsule': {
        'Good': [15571],
        'Crack': [16384, 474],
        'Faulty_Imprint': [40, 1118, 88, 62, 32896, 1188],
        'Poke': [47, 4802],
        'Scratch': [69280, 266],
        'Squeeze': [97635]
    },
    'carpet': {
        'Good': [15571],
        'Color': [3894],
        'Cut': [26028],
        'Hole': [39, 1254],
        'Metal_Contamination': [30207, 62, 21564, 27303],
        'Thread': [6997]
    },
    'grid': {
        'Good': [15571],
        'Bent': [33, 306],
        'Broken': [77755],
        'Glue': [16443, 361],
        'Metal_Contamination': [30207, 62, 21564, 27303],
        'Thread': [6997]
    },
    'hazelnut': {
        'Good': [15571],
        'Crack': [16384, 474],
        'Cut': [26028],
        'Hole': [39, 1254],
        'Print': [8642]
    },
    'leather': {
        'Good': [15571],
        'Color': [3894],
        'Cut': [26028],
        'Fold': [37, 703],
        'Glue': [16443, 361],
        'Poke': [47, 4802]
    },
    'metal_nut': {
        'Good': [15571],
        'Bent': [33, 306],
        'Color': [3894],
        'Flip': [49260],
        'Scratch': [69280, 266]
    },
    'pill': {
        'Good': [15571],
        'Color': [3894],
        'Combined': [82946],
        'Contamination': [21564, 27303],
        'Crack': [16384, 474],
        'Faulty_Imprint': [40, 1118, 88, 62, 32896, 1188],
        'Pill_Type': [49, 616, 62, 941],
        'Scratch': [69280, 266]
    },
    'screw': {
        'Good': [15571],
        'Manipulated_Front': [2997, 532, 7913, 62, 19265],
        'Scratch_Head': [69280, 266, 62, 12626],
        'Scratch_Neck': [69280, 266, 62, 88512],
        'Thread_Side': [6997, 62, 14026],
        'Thread_Top': [6997, 62, 8594]
    },
    'tile': {
        'Good': [15571],
        'Crack': [16384, 474],
        'Glue_Strip': [16443, 361, 62, 66300],
        'Gray_Stroke': [41299, 62, 800, 4845],
        'Oil': [46, 321],
        'Rough': [79, 1206]
    },
    'toothbrush': {
        'Good': [15571],
        'Defective': [2685, 724]
    },
    'transistor': {
        'Good': [15571],
        'Bent_Lead': [33, 306, 62, 37507],
        'Cut_Lead': [26028, 62, 37507],
        'Damaged_Case': [49713, 62, 11733],
        'Misplaced': [44934, 40804]
    },
    'wood': {
        'Good': [15571],
        'Color': [3894],
        'Combined': [82946],
        'Hole': [39, 1254],
        'Liquid': [88122],
        'Scratch': [69280, 266]
    },
    'zipper': {
        'Good': [15571],
        'Broken_Teeth': [77755, 62, 3251, 774],
        'Combined': [82946],
        'Fabric_Border': [37, 29887, 62, 33818],
        'Fabric_Interior': [37, 29887, 62, 85036],
        'Rough': [79, 1206],
        'Split_Teeth': [20803, 62, 3251, 774],
        'Squeezed_Teeth': [50, 593, 10033, 62, 3251, 774]
    }
}

# VisA dataset token mappings
VISA_TOKEN_IDS = {
    'PCB1': {
        'Good': [15571],
        'bent': [29809],
        'melt': [73041],
        'scratch': [83765],
        'missing': [31716]
    },
    'PCB2': {
        'Good': [15571],
        'bent': [29809],
        'melt': [73041],
        'scratch': [83765],
        'missing': [31716]
    },
    'PCB3': {
        'Good': [15571],
        'bent': [29809],
        'melt': [73041],
        'scratch': [83765],
        'missing': [31716]
    },
    'PCB4': {
        'Good': [15571],
        'burnt': [18405],
        'dirt': [41189],
        'damage': [11482],
        'missing': [31716],
        'scratch': [83765],
        'wrong place': [16841, 2551],
        'extra': [4960]
    },
    'Capsules': {
        'Good': [15571],
        'bubble': [42342],
        'discolor': [37002],
        'scratch': [83765],
        'leak': [24324],
        'misshape': [5766, 29982]
    },
    'Candles': {
        'Good': [15571],
        'chunk of wax missing': [29857, 315, 75328, 7566],
        'foreign particles on candle': [12551, 18998, 389, 88680],
        'different colour spot': [2487, 12081, 7702],
        'damaged corner of packaging': [20123, 9224, 315, 24136],
        'weird candle wick': [16682, 88680, 296, 850],
        'wax melded out of the candle': [75328, 11273, 291, 700, 315, 279, 88680],
        'extra wax in candle': [4960, 75328, 304, 88680]
    },
    'Macaronis1': {
        'Good': [15571],
        'chip around edge and corner': [16797, 2163, 6821, 323, 9224],
        'small scratches': [3650, 25936, 288],
        'different colour spot': [2487, 12081, 7702],
        'middle breakage': [6534, 1438, 425],
        'similar colour spot': [4428, 12081, 7702],
        'small cracks': [3650, 46406]
    },
    'Macaronis2': {
        'Good': [15571],
        'breakage down the middle': [9137, 425, 1495, 279, 6534],
        'small scratches': [3650, 25936, 288],
        'color spot similar to the object': [3677, 7702, 4428, 311, 279, 1928],
        'different color spot': [2487, 3124, 7702],
        'small chip around edge': [3650, 16797, 2163, 6821],
        'small cracks': [3650, 46406]
    },
    'Cashew': {
        'Good': [15571],
        'burnt': [18405],
        'corner or edge breakage': [22248, 442, 6821, 1438, 425],
        'different colour spot': [2487, 12081, 7702],
        'middle breakage': [6534, 1438, 425],
        'small holes': [3650, 20349],
        'same colour spot': [1917, 12081, 7702],
        'small scratches': [3650, 25936, 288],
        'stuck together': [23040, 3584]
    },
    'ChewingGum': {
        'Good': [15571],
        'chunk of gum missing': [29857, 315, 33795, 7566],
        'corner missing': [22248, 7566],
        'scratches': [62271, 288],
        'small cracks': [3650, 46406],
        'similar colour spot': [4428, 12081, 7702]
    },
    'Fryum': {
        'Good': [15571],
        'burnt': [18405],
        'similar colour spot': [4428, 12081, 7702],
        'corner or edge breakage': [22248, 442, 6821, 1438, 425],
        'middle breakage': [6534, 1438, 425],
        'small scratches': [3650, 25936, 288],
        'different colour spot': [2487, 12081, 7702],
        'fryum stuck together': [69, 894, 370, 23040, 3584]
    },
    'PipeFryum': {
        'Good': [15571],
        'burnt': [18405],
        'corner and edge breakage': [22248, 323, 6821, 1438, 425],
        'different colour spot': [2487, 12081, 7702],
        'small scratches': [3650, 25936, 288],
        'small cracks': [3650, 46406],
        'middle breakage': [6534, 1438, 425],
        'similar colour spot': [4428, 12081, 7702],
        'stuck together': [23040, 3584]
    }
}


def get_token_ids_for_category(dataset: str, category: str) -> Dict[str, List[int]]:
    """Get token ID mappings for a specific category.
    
    Args:
        dataset: Dataset name ('mvtec' or 'visa')
        category: Category name
        
    Returns:
        Dictionary mapping keywords to token IDs
    """
    if dataset.lower() == 'mvtec':
        return MVTEC_TOKEN_IDS.get(category, {})
    elif dataset.lower() == 'visa':
        return VISA_TOKEN_IDS.get(category, {})
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def get_all_categories(dataset: str) -> List[str]:
    """Get all categories for a dataset.
    
    Args:
        dataset: Dataset name ('mvtec' or 'visa')
        
    Returns:
        List of category names
    """
    if dataset.lower() == 'mvtec':
        return list(MVTEC_TOKEN_IDS.keys())
    elif dataset.lower() == 'visa':
        return list(VISA_TOKEN_IDS.keys())
    else:
        raise ValueError(f"Unknown dataset: {dataset}")