leather = """
**Good** : The leather is in perfect condition with notable visible defects compared to the reference image.
**Color** : The leather has discoloration, uneven shading, or unexpected color variations.
**Cut** : The leather surface has visible cuts, slits, or sharp-edged damage.
**Fold** : The leather has creases or folds that affect its smoothness.
**Glue** : Excess glue or adhesive residue is visible on the leather surface.
**Poke** : The leather has small punctures or holes.
"""

bottle = """
**Broken_Large** : The bottle displays severe damage. This includes large, prominent cracks that may extend over significant portions of the bottle, major deformations, or missing parts that compromise the overall structure.
**Broken_Small** : The bottle exhibits subtle structural imperfections. Look for fine, hairline cracks, minor dents, or slight deformations that do not entirely break the bottle’s integrity but are still abnormal.
**Contamination** : The bottle shows signs of external foreign matter. This could be dust, smudges, liquid stains, or any unwanted marks that alter the clean surface of the bottle.
**Good** : The bottle is in excellent condition with a smooth, uniform appearance, free from any structural damage or contamination.
"""

screw = """
**Good** : The screw is in perfect condition with no visible defects.
**Manipulated_Front** : The front part of the screw, including the head, shows signs of manipulation or deformation.
**Scratch_Head** : The head of the screw has visible scratches, dents, or surface damage.
**Scratch_Neck** : The neck or shaft of the screw has visible scratches, abrasions, or surface damage.
**Thread_Side** : The sides of the screw’s threads show irregularities, such as missing or damaged thread lines.
**Thread_Top** : The top portion of the screw's threads has visible damage or wear, possibly causing issues with threading.
"""

hazlenut = """
**Good** : The hazelnut is in perfect condition with no visible defects.
**Crack** : The hazelnut shell has visible cracks or fractures.
**Cut** : The hazelnut is partially sliced or has unnatural cuts.
**Hole** : There is a hole in the hazelnut shell, possibly caused by external damage or pests.
**Print** : The hazelnut has unwanted markings, stains, or imprints on its surface.
"""

grid = """
**Good** : The grid is in perfect condition with no visible defects.
**Bent** : The grid structure is deformed, with noticeable bending or warping.
**Broken** : One or more parts of the grid are fractured, snapped, or missing.
**Glue** : Excess glue or adhesive is visible on the grid.
**Metal_Contamination** : Foreign metallic objects or particles are present on the grid.
**Thread** : Loose or stray threads are attached to the grid.
"""

cable = """
**Good** : The cable is in perfect condition with no visible defects.
**Bent_Wire** : The wire inside the cable is bent or deformed abnormally.
**Swap** : The internal wires are swapped or misaligned.
**Combined** : Two or more wires are merged together incorrectly.
**Cut_Inner_Insulation** : The inner insulation of the wire is damaged or cut.
**Cut_Outer_Insulation** : The outer protective insulation of the cable is damaged or cut.
**Missing_Cable** : The entire cable is missing.
**Missing_Wire** : One or more internal wires are missing inside the cable.
**Poke_Insulation** : The insulation has punctures or holes, exposing the internal wire.
"""

capsule = """
**Good** : The capsule is in perfect condition with no visible defects.
**Crack** : The capsule has visible cracks or fractures on its surface.
**Faulty_Imprint** : The text or marking on the capsule is incomplete, smudged, or incorrectly printed.
**Poke** : The capsule surface has small punctures or holes.
**Scratch** : The capsule surface has noticeable scratches or abrasions.
**Squeeze** : The capsule is deformed due to external pressure, causing it to be misshapen.
"""

carpet = """
**Good** : The carpet is in perfect condition with no visible defects.
**Color** : The carpet has discoloration, fading, or inconsistent color patches.
**Cut** : The carpet has visible cuts or slits.
**Hole** : There is a hole in the carpet where the material is missing.
**Metal_Contamination** : Foreign metallic objects or particles are embedded in the carpet.
**Thread** : Loose, frayed, or missing threads are present on the carpet surface.
"""

metal_nut = """
**Good** : The metal nut is in perfect condition with no visible defects.
**Bent** : The metal nut is deformed or misshapen due to external force.
**Color** : The metal nut has discoloration, rust, or an inconsistent surface finish.
**Flip** : The metal nut is positioned incorrectly, showing the wrong side or orientation.
**Scratch** : The metal nut has visible scratches, abrasions, or surface damage.
"""

pill = """
**Color** : The pill has discoloration, fading, or inconsistent color patches.
**Combined** : Multiple pills are stuck together or fused, forming an irregular shape.
**Contamination** : The pill has foreign substances such as dust, dirt, or liquid stains.
**Crack** : The pill has visible cracks, fractures, or broken parts.
**Faulty_Imprint** : The imprint on the pill is missing, distorted, or unclear.
**Good** : The pill is in perfect condition with no visible defects.
**Pill_Type** : The detected pill does not match the expected shape, size, or marking of the correct pill type.
**Scratch** : The pill has surface scratches or abrasions.
"""

tile = """
**Crack** : The tile has visible cracks or fractures that compromise its structure.
**Glue_Strip** : There is excess glue or adhesive residue visible on the surface of the tile, often in strip-like formations.
**Good** : The tile is in perfect condition with no visible defects.
**Gray_Stroke** : The tile has a gray stroke, line, or stain, which could be due to surface contamination or manufacturing defects.
**Oil** : The tile has visible oil stains or greasy marks on the surface.
**Rough** : The tile has an uneven, rough surface, possibly due to manufacturing issues or wear.
"""

toothbrush = """
**Defective** : The toothbrush has visible defects, such as bent bristles, missing or broken parts, or other physical damage.
**Good** : The toothbrush is in perfect condition with no visible defects.
"""

transistor = """
**Bent_Lead** : The leads (wires) of the transistor are bent or misshapen, compromising the component's functionality.
**Cut_Lead** : One or more leads of the transistor are cut, broken, or shortened, which could prevent proper electrical connection.
**Damaged_Case** : The outer casing of the transistor is cracked, chipped, or broken, which could expose internal components or compromise the structure.
**Good** : The transistor is in perfect condition with no visible defects.
**Misplaced** : The leads or internal components are incorrectly positioned, misaligned, or not properly assembled.
"""

wood = """
**Color** : The wood has uneven color, discoloration, fading, or visible color patches that are not part of the normal pattern.
**Combined** : Two or more pieces of wood are improperly joined or fused together, creating an irregular shape or seam.
**Good** : The wood is in perfect condition with no visible defects.
**Hole** : There are visible holes, gaps, or missing sections of the wood, compromising its structure.
**Liquid** : The wood has visible liquid stains or wetness, such as water, oil, or other fluids on the surface.
**Scratch** : The wood has surface scratches, abrasions, or marks from handling or external factors.
"""

zipper = """
**Broken_Teeth** : The teeth of the zipper are broken or chipped, preventing proper closure.
**Combined** : The zipper teeth are misaligned or the slider is improperly positioned, causing it to not function properly.
**Fabric_Border** : The fabric around the zipper is damaged, frayed, or torn.
**Fabric_Interior** : The inner fabric of the zipper area is damaged or worn, affecting its functionality or appearance.
**Good** : The zipper is in perfect condition with no visible defects.
**Rough** : The zipper feels rough to the touch due to uneven teeth or damage that causes difficulty in sliding.
**Split_Teeth** : Some of the zipper teeth have split, causing a gap between them, which affects proper engagement.
**Squeezed_Teeth** : The zipper teeth are squeezed together, preventing them from properly engaging or meshing.
"""

mvtec_ad_prompt = {
    "leather": leather,
    "bottle": bottle,
    "screw": screw,
    "hazelnut": hazlenut,
    "grid": grid,
    "cable": cable,
    "capsule": capsule,
    "carpet": carpet,
    "metal_nut": metal_nut,
    "pill": pill,
    "tile": tile,
    "toothbrush": toothbrush,
    "transistor": transistor,
    "wood": wood,
    "zipper": zipper,
}


PCB1 = """
**bent** : The pin is deformed or bent from its original shape
**melt** : Solder is melted excessively, causing defects such as shorts, bridges, or splashes of solder in inappropriate areas
**scratch** : Visible scratch marks are present on the PCB surface
**missing** : Some components on the PCB are absent or missing
"""

PCB2 = """
**bent** : The pin is deformed or bent from its original shape
**melt** : Solder is melted excessively, causing defects such as shorts, bridges, or splashes of solder in inappropriate areas
**scratch** : Visible scratch marks are present on the PCB surface
**missing** : Some components on the PCB are absent or missing
"""

PCB3 = """
**bent** : The pins or attached components are deformed or bent out of shape
**melt** : Solder is melted improperly, causing shorts, bridges, or splashes of solder in unintended areas
**scratch** : Visible scratch marks are present on the PCB surface
**missing** : One or more components on the PCB are missing
"""

PCB4 = """
**burnt** : There are burnt areas on the board
**dirt** : There are dirty or contaminated areas
**damage** : There are damaged parts on the PCB
**missing** : Some components are missing from the PCB
**scratch** : There are scratch marks on the PCB
**wrong place** : A component is assembled in the wrong position
**extra** : Foreign substances or extra components are attached to the PCB
"""

Capsules = """
**bubble** : There are bubbles present on the capsule surface
**discolor** : Inappropriate discoloration is found on the capsule
**scratch** : There are scratches on the capsule surface
**leak** : The contents of the capsule are leaking out
**misshape** : The capsule is deformed, appearing swollen, compressed, or misshapen beyond its typical form
"""

Candles = """
**chunk of wax missing** : There is a part missing from the wax, leaving a noticeable dent
**foreign particles on candle** : Impurities are mixed into the candle, resulting in foreign particles being present
**different colour spot** : A spot of a different color is visible on the wax surface
**damaged corner of packaging** : The packaging at the edge of the candle is damaged
**weird candle wick** : The candle wick is either too short, too long, or not positioned at the center
**wax melded out of the candle** : There is a melted area where the wax has flowed out of the candle
**extra wax in candle** : Additional wax is smeared onto the candle, appearing as excess material
"""

Macaronis1 = """
**chip around edge and corner** : The edge or corner of the object is chipped or broken
**small scratches** : There are visible scratch marks on the surface
**different colour spot** : A spot with a distinctly different color is present
**middle breakage** : There is a broken area located in the middle section
**similar colour spot** : A spot with a similar color tone to the macaroni is observed
**small cracks** : Small cracks are present on the surface
"""

Macaronis2 = """
**breakage down the middle** : There is a broken area inside with a hole in the middle
**small scratches** : There are visible scratch marks
**color spot similar to the object** : There are spots that are similar in color to the macaroni itself
**different color spot** : There are spots of a different color present
**small chip around edge** : The edge is chipped and damaged at the corner
**small cracks** : There are visible cracks or broken areas
"""

Cashew = """
**burnt** : Burnt or scorched areas are present
**corner or edge breakage** : Chipped or broken edges or corners
**different colour spot** : Presence of spots with different colors
**middle breakage** : Broken or damaged areas in the middle section
**small holes** : Visible small holes on the surface
**same colour spot** : Presence of spots with similar colors
**small scratches** : Scratch marks are visible
**stuck together** : Multiple cashews are stuck together
"""

ChewingGum = """
**chunk of gum missing** : A portion of the gum is missing
**corner missing** : The corner of the gum is missing
**scratches** : There are scratch marks
**small cracks** : There are small cracks
**similar colour spot** : There is a spot of similar colour
"""

Fryum = """
**burnt** : Burnt areas are present, showing signs of scorching or charring
**similar colour spot** : Spots with similar color appear on the surface
**corner or edge breakage** : There is breakage or chipping along the corner or edge
**middle breakage** : A broken or cracked area is visible in the middle section
**small scratches** : Small scratch marks can be observed
**different colour spot** : Spots with different colors are present, differing from the base color
**fryum stuck together** : Multiple fryums are stuck together, forming an unintended cluster
"""

PipeFryum = """
**burnt** : Burnt marks or signs of scorching are present
**corner and edge breakage** : Chipped or broken areas are observed along the corners or edges
**different colour spot** : Spots of a different color are visible
**small scratches** : There are visible scratch marks
**small cracks** : Cracks or fractures are present
**middle breakage** : There is a breakage located near the center
**similar colour spot** : Spots with a color similar to the surrounding area are visible
**stuck together** : Multiple pipe fryums are stuck together
"""

visa_prompt = {
    # Keys match actual folder names in VisA dataset
    "pcb1": PCB1,
    "pcb2": PCB2,
    "pcb3": PCB3,
    "pcb4": PCB4,
    "capsules": Capsules,
    "candle": Candles,
    "macaroni1": Macaronis1,
    "macaroni2": Macaronis2,
    "chewinggum": ChewingGum,
    "fryum": Fryum,
    "pipe_fryum": PipeFryum,
    "cashew": Cashew,
}
