#  Copyright (c) 2026 Parallel Squared Technology Institute
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#          http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

#######
#Parse peptide strings, fragments and modifications from spectral libraries 
import hashlib
import random
import re
from src.utils.chem import mass
from src.utils.errors import JModError
from src.utils.logger import logger

# The modifications in front of the first residue: N-terminal ones, as DIA-NN
# writes them, e.g. "(UniMod:1)" in "(UniMod:1)PEPTIDEK"
_NTERM_MODS = re.compile(r"(?:\([^()]*\)|\[[^\[\]]*\])*")

# An I outside any modification's brackets: a residue
_RESIDUE_I = re.compile(r"I(?![^()\[\]]*[)\]])")


def il_form(seq: str) -> str:
    """*seq* with every isoleucine residue written as leucine, so sequences
    that differ only in I and L, which have the same mass and fragments,
    compare equal.  Modification names are left as they are.

    >>> il_form("PEPTIDEK(SILAC-K8)")
    'PEPTLDEK(SILAC-K8)'
    """
    return _RESIDUE_I.sub("L", seq) if "I" in seq else seq


def split_nterm(seq: str) -> tuple[str, str]:
    """Split *seq* into its N-terminal modifications and the rest.

    N-terminal modifications are written in front of the first residue, as
    DIA-NN writes them.  Every library sequence uses this form.

    >>> split_nterm("(UniMod:1)(mTRAQ-0)PEPTIDEK(mTRAQ-0)")
    ('(UniMod:1)(mTRAQ-0)', 'PEPTIDEK(mTRAQ-0)')
    >>> split_nterm("PEPTIDEK")
    ('', 'PEPTIDEK')
    """
    nterm = _NTERM_MODS.match(seq).group(0)
    return nterm, seq[len(nterm):]

def parse_peptide(seq: str) -> list[str]:
    """Parse a peptide sequence into individual amino acids with their modifications.
    
    This function takes a peptide sequence string that may contain modifications
    in brackets (parentheses or square brackets) and splits it into a list where
    each element is an amino acid, potentially with its associated modifications.
    Modifications are kept attached to their preceding amino acid.
    
    Parameters
    ----------
    seq : str
        A peptide sequence string, potentially containing modifications in 
        parentheses () or square brackets []. 
        Examples: "PEPTIDE", "PEP(+79.97)TIDE", "K[+42]PEPTIDE"
    
    Returns
    -------
    list[str]
        A list where each element is a single amino acid (single letter code)
        potentially followed by its modification(s) in brackets.
        
    Examples
    --------
    >>> parse_peptide("PEPTIDE")
    ['P', 'E', 'P', 'T', 'I', 'D', 'E']
    
    >>> parse_peptide("PEP(+79.97)TIDE")
    ['P', 'E', 'P(+79.97)', 'T', 'I', 'D', 'E']
    
    >>> parse_peptide("K(mTRAQ)PEPTIDE(+15.99)R")
    ['K(mTRAQ)', 'P', 'E', 'P', 'T', 'I', 'D', 'E(+15.99)', 'R']
    
    >>> parse_peptide("C[+57.02]PEPTIDE")
    ['C[+57.02]', 'P', 'E', 'P', 'T', 'I', 'D', 'E']

    >>> parse_peptide("(mTRAQ)K(mTRAQ)PEPTIDE")
    ['K(mTRAQ)(mTRAQ)', 'P', 'E', 'P', 'T', 'I', 'D', 'E']
    
    >>> parse_peptide("")
    []
    
    Notes
    -----
    - Modifications must be properly closed with matching brackets
    - Nested brackets are handled correctly
    - N-terminal modifications (in front of the first residue) are added to the
      first residue's token, after its own modifications.  The tokens are for
      mass calculations, where the two are the same; code that writes sequences
      keeps the N-terminal ones in front (see split_nterm)
    - Both parentheses () and square brackets [] are supported for modifications
    """
    nterm, seq = split_nterm(seq)
    ### extract all [] or () from seq with preceding AA
    close_d = {"[": "]", "(": ")"}
    new_seq = []
    s_idx = 0
    current = ""

    while s_idx < len(seq):
        s = seq[s_idx]

        if s in "[(":
            # Handle modifications in brackets
            opener = s
            bracket_content = s
            s_idx += 1
            while s_idx < len(seq) and seq[s_idx] != close_d[opener]:
                bracket_content += seq[s_idx]
                s_idx += 1
            bracket_content += seq[s_idx]  # Add closing bracket

            if current:  
                current += bracket_content  # Attach modification to the preceding letter
            else:  
                new_seq.append(bracket_content)  # Handle edge cases where the sequence starts with a modification

        else:
            if current:
                new_seq.append(current)  # Save previous character/modification
            current = s  # Start a new character

        s_idx += 1

    if current:  # Append the last residue
        new_seq.append(current)

    if nterm:
        if new_seq:
            new_seq[0] += nterm
        else:
            new_seq.append(nterm)

    return new_seq
    
def extract_mod(AA: str) -> list[str]:
    """Extract all modifications from an amino acid string.
    
    This function takes a string representing an amino acid with potential
    modifications in brackets (parentheses or square brackets) and returns
    a list of all modifications found, including their enclosing brackets.
    
    Parameters
    ----------
    AA : str
        A string representing an amino acid with potential modifications.
        Can be just an amino acid letter (e.g., "K") or an amino acid
        with modifications in parentheses or square brackets.
        Examples: "K", "K(mTRAQ)", "C[+57.02]", "K(mTRAQ)(+42)"
    
    Returns
    -------
    list[str]
        A list of all modifications found in the input string, where each
        modification includes its enclosing brackets. Returns an empty list
        if no modifications are found.
        
    Examples
    --------
    >>> extract_mod("K")
    []
    
    >>> extract_mod("K(mTRAQ)")
    ['(mTRAQ)']
    
    >>> extract_mod("E(+15.99)")
    ['(+15.99)']
    
    >>> extract_mod("C[+57.02]")
    ['[+57.02]']
    
    >>> extract_mod("K(mTRAQ)(+42)")
    ['(mTRAQ)', '(+42)']
    
    >>> extract_mod("S(Phospho)[+80]")
    ['(Phospho)', '[+80]']
    
    Notes
    -----
    - The function preserves the bracket type (parentheses or square brackets)
    - Multiple modifications on the same amino acid are returned as separate elements
    - The function handles nested brackets correctly using a bracket counter
    - Modifications are returned in the order they appear in the input
    - The amino acid letter itself is not included in the output
    
    See Also
    --------
    parse_peptide : Parse entire peptide sequences with modifications
    """
    close_d = {"[":"]","(":")"}
    mods = []
    s_idx=0
    current= ""
    b_count = 0
    while s_idx<len(AA):
        s= AA[s_idx]
        if s_idx==0 and s not in "[(":
            pass
        elif s_idx!=0 and s not in "[(":
            mods.append(current)
            current= s
        
        elif s in "[(":
            b_count +=1
            opener = s
            current+=s
            while s!=close_d[opener] and b_count!=0:
                if s==close_d[opener]:
                    b_count-=1
                elif s in "[(":
                    b_count+=1
                s_idx+=1
                s= AA[s_idx]
                current+=s
            mods.append(current)
            current= ""
        s_idx+=1
    return mods
        
## split up the fragment name (b/y)(-loss)(frag index)_charge
def split_frag_name(ion_type: str) -> tuple[str, int, str, str]:
    """Split a fragment ion name into its component parts.
    
    This function parses mass spectrometry fragment ion notation and extracts
    the ion type, fragment index, optional neutral loss, and charge state.
    Fragment names follow the format: (ion_type)(index)(-loss)_(charge)
    where the loss component is optional.
    
    Parameters
    ----------
    ion_type : str
        A fragment ion name in standard mass spectrometry notation.
        Format: (b/y/a/c/x/z)(index)(-loss)_(charge)
        Examples: "b5_2", "y10-H2O_1", "b3-NH3_2", "y7_1"
    
    Returns
    -------
    tuple[str, int, str, str]
        A tuple containing four elements:
        - frag_type (str): The ion series type (e.g., 'b', 'y', 'a', 'c', 'x', 'z')
        - frag_idx (int): The fragment index number
        - loss (str): The neutral loss notation (e.g., 'H2O', 'NH3'), empty string if no loss
        - frag_z (str): The charge state as a string (e.g., '1', '2', '3')
    
    Examples
    --------
    >>> split_frag_name("b5_2")
    ('b', 5, '', '2')
    
    >>> split_frag_name("y10-H2O_1")
    ('y', 10, 'H2O', '1')
    
    >>> split_frag_name("b3-NH3_2")
    ('b', 3, 'NH3', '2')
    
    >>> split_frag_name("a12_3")
    ('a', 12, '', '3')
    
    >>> split_frag_name("y7-H3PO4_1")
    ('y', 7, 'H3PO4', '1')
    
    Notes
    -----
    - The function expects the charge to be separated by an underscore '_'
    - Neutral losses are indicated by a hyphen '-' after the fragment index
    - Common neutral losses include H2O (water), NH3 (ammonia), H3PO4 (phosphoric acid)
    - The function supports standard ion series: a, b, c (N-terminal) and x, y, z (C-terminal)
    - The charge state is returned as a string, not an integer
    
    Raises
    ------
    ValueError
        If the input string doesn't contain an underscore to separate charge state
    
    See Also
    --------
    fragment_seq : Uses split_frag_name to determine fragment sequences
    convert_frags : Processes fragment information for decoy generation
    """
    frag_name,frag_z = ion_type.split("_")
    loss_check = frag_name.split("-")
    loss = ""
    if len(loss_check)>1:
        frag_name,loss = loss_check
    frag_type = frag_name[0]
    frag_idx = int(frag_name[1:])
    
    return frag_type,frag_idx,loss,frag_z
    
########### Decoy functions
#Store somewhere easier to find. 
diann_rules = {
                'G':'L',
                 'A':'L',
                 'V':'L',
                 'L':'V',
                 'I':'V',
                 'F':'L',
                 'M':'L',
                 'P':'L',
                 'W':'L',
                 'S':'T',
                 'C':'S',
                 'T':'S',
                 'Y':'S',
                 'H':'S',
                 'K':'L',
                 'R':'L',
                 'Q':'N',
                 'E':'D',
                 'N':'Q',
                 'D':'E'
                 }

def untag_sequences(seqs, mass_tag, SILAC) -> list[str]:
    """*seqs* with every mass tag and SILAC channel label removed, e.g.
    "PEPTIDEK(mTRAQ-4)" -> "PEPTIDEK".  untag_prec is this plus the charge.

    *mass_tag* and *SILAC* are the tag objects in use, or None.
    """
    untagged = list(seqs)
    for label in (mass_tag, SILAC):
        if label:
            untagged = [re.sub(f"(\\({label.name}-\\d+\\))?", "", peptide) for peptide in untagged]
    return untagged

def tag_site_residues(mass_tag) -> str:
    """The residues *mass_tag* labels (its rules without the N-terminus, 'n'),
    e.g. 'K' for PSMtag; '' without a tag."""
    return mass_tag.rules.replace("n", "") if mass_tag is not None else ""


def tag_anchors(tokens, tags=None, tag_sites="") -> list:
    """The positions of *tokens* that rev_tag keeps in place: those carrying a
    tag (*tags*, one list per token, from a tagged sequence), or, in an
    untagged sequence, those whose residue is in *tag_sites*
    (tag_site_residues), where the tag will go."""
    if tags is not None and any(tags):
        return [i for i, t in enumerate(tags) if t]
    return [i for i, t in enumerate(tokens) if t[0] in tag_sites] if tag_sites else []


def decoy_permutation(tokens, rules: str, anchored=()) -> list:
    """Index permutation that change_seq applies for 'rev', 'rev_nc', 'rev_tag'
    or 'shuffle'. Single source of truth for which decoy a peptide becomes:
    both the string path (change_seq) and the columnar decoy builder use it.

    tokens : tag-stripped residue tokens (mods still attached), as produced
             by parse_peptide from the sequence without its N-terminal
             modifications (split_nterm).
    anchored : positions that carry the mass tag ('rev_tag' keeps them fixed).
    """
    n = len(tokens)
    if rules == "rev":
        return list(range(n - 2, -1, -1)) + [n - 1]
    if rules == "rev_nc":
        return [0] + list(range(n - 2, 0, -1)) + [n - 1]
    if rules == "rev_tag":
        # Reverse, keeping every tagged position and the C-terminal residue in
        # place (N-terminal tags already stay at position 0).  The mass tag then
        # sits at the same positions in target and decoy, so each b and y ion
        # carries the same number of tags in both.  Under 'rev', a tagged
        # residue moves to its mirror position -- a penultimate tagged K to the
        # N-terminus, putting the decoy's tags on the opposite ion series from
        # its target's -- and such decoys are not a valid null for their
        # targets.  Without a tag nothing is anchored and this is 'rev'.
        fixed = set(anchored) | {n - 1}
        free = [i for i in range(n) if i not in fixed]
        perm = list(range(n))
        for i, j in zip(free, reversed(free)):
            perm[i] = j
        return perm
    if rules == "shuffle":
        # Shuffle body (all but C-term), keeping mods attached to their AA.
        # Seed on the tag-stripped sequence so all channels get the same shuffle.
        seed_str = "decoy:" + "".join(tokens)
        base_seed = int(hashlib.md5(seed_str.encode()).hexdigest(), 16)
        if n > 2 and len(set(tokens[:-1])) > 1:
            for attempt in range(3):
                rng = random.Random(base_seed + attempt)
                body = list(range(n - 1))
                rng.shuffle(body)
                perm = body + [n - 1]
                if [tokens[i] for i in perm] != list(tokens):
                    return perm
        # Too few unique residues, or all 3 attempts matched original — reverse
        return list(range(n - 2, -1, -1)) + [n - 1]
    raise ValueError("Unavailable rules selected")


def change_seq(seq: str, rules: str, tag=None, tag_sites="") -> str:
    """Modifies a peptide sequence to create a complementary decoy sequence.
    Uses either the sequence reversal method, the DIA-NN rules for sequence
    'mutation', or random shuffling.

    Parameters
    ----------
    seq : str
        The original peptide sequence
    rules : str
        Method to modify string ('rev', 'rev_nc', 'rev_tag', 'diann', or 'shuffle')
    tag : massTag, optional
        Channel label tag. When provided, tags are stripped before
        transformation and re-applied afterward so all channels get
        the same underlying decoy sequence.
    tag_sites : str, optional
        For an untagged *seq* that a mass tag will label later: the residues
        it labels (tag_site_residues).  'rev_tag' keeps them in place, as it
        keeps the tagged positions of a tagged *seq*, so both give the same
        decoy.

    N-terminal modifications (in front of the first residue, see split_nterm)
    stay at the N-terminus; all other modifications and tags follow their
    residue.

    Returns
    -------
    str
        The modified sequence

    Example
    -------
    >>> change_seq("PEPTIDE", "diann")
    "LDLSVED"
    >>> change_seq("PEPTIDE", "rev")
    "EDITPEP"
    >>> change_seq("(UniMod:1)PEPTIDEK", "rev")
    "(UniMod:1)EDITPEPK"
    """
    # seq: list of AAs
    # frags: dictionary of frags
    # re.findall("([A-Z](?:\(.*?\))?)",peptide)
    if type(seq)==str:
        nterm, body = split_nterm(seq)
        seq = parse_peptide(body)
    else:
        nterm = ""
    # else:
    #     seq = [re.sub("\(.*\)","",aa) for aa in seq]\
        
    if tag:
       tags = [re.findall(rf"(\({tag.name}.*?\))",i) for i in seq]
       seq = [re.sub(rf"(\({tag.name}.*?\))","",i) for i in seq]
    else:
        tags = [[] for i in seq]

    #mods = [extract_mod(i) for i in seq]
    ## assume AA is the first
    #untag_seq = [i[0] for i in seq]

    if rules=="diann":
        new_split_seq = [diann_rules[aa] for aa in seq]
        perm = list(range(len(seq)))
    elif rules in ("rev", "rev_nc", "rev_tag", "shuffle"):
        perm = decoy_permutation(seq, rules, anchored=tag_anchors(seq, tags, tag_sites))
        new_split_seq = [seq[i] for i in perm]
    else:
        raise JModError("Unavailable rules selected")
    # elif rules==None:
    #     new_seq = "".join(seq)
    
    # Residue tags follow their residue; N-terminal ones are in nterm
    new_tags = [tags[i] for i in perm]
    new_seq = nterm + "".join([i+"".join(j) for i,j in zip(new_split_seq, new_tags)])
    
    return new_seq


def convert_prec_mz(seq: str, z: int = 1, mass_dict: dict[str, float] = {}) -> float:
    """Gets the precursors m/z for a peptide sequence given the
    amino acid sequence and the charge state. Accepts sequences with modifications
    in '(' brackets  

    Parameters
    ----------
    seq : str
        The original peptide sequence 
    z : int
        The charge state of the peptide (default is 1)
    mass_dict : dict[str, float], optional
        A dictionary mapping modification tags (e.g., 'Phospho', 'mTRAQ-0') to their mass shifts.
        Defaults to empty dict.

    Returns
    -------
    float
        The unmodified m/z ratio of the peptide 
    
    Example
    -------
    >>> change_seq("PEPTIDE", 2)
    "LDLSVED"
    >>> change_seq("PEPTIDE", 3)
    "LDLSVED"
    """
        
    #Identifies modifications within the sequence 
    split_seq = re.findall(r"([A-Z](?:\(.*?\))?)",seq)
    mods = [re.findall(r"\((.*?)\)",i) for i in split_seq]
    
    ## assume AA is the first. P(+79.97) or K(mTRAQ-0) for example 
    unmod_seq = [i[0] for i in split_seq]
    
    unmod_mass = mass.fast_mass(unmod_seq,charge=z)
    
    # if config.tag:
    #	tag_masses = sum([config.tag.mass_dict[j] for i in mods for j in i if j in config.tag.mass_dict])
    #else: 
    # 	tag_masses = 0
    
    # Compute total mass of the modifications in the provided mass_dict
    tag_masses = sum(
        mass_dict.get(j, 0.0) for sublist in mods for j in sublist
    )

    return unmod_mass+(tag_masses)/z

## update to work for mTRAQ
## Note: unsure if this works for modifications
####  TO DO:   Need to add tag masses to larger dict with modifications included 
#@profile
def convert_frags(seq: str,frags: dict[str, list[float]],mod_table: dict[str, float],rules: str = diann_rules, tag=None) -> dict[str, list[float]]:
    """Gets the precursors m/z for a peptide sequence given the
    amino acid sequence and the charge state. Accepts sequences with modifications
    in '(' brackets  

    Parameters
    ----------
    seq : str
        The original peptide sequence 
    frags : dict[str, list[float]]
        Maps the fragment names (e.g., 'b3_2') to a list containing the m/z ratio and intensity.
        Fragment names have format (b/y)(frag index)_charge, e.g., 'b3_2' for b ion 3 with charge 2.
    mod_table : dict[str, float]
        The modification masses, by name (spec_lib.mod_table).
    rules : str
        Method to modify string (must either be 'rev' or 'diann')


    Returns
    -------
    float
        The unmodified m/z ratio of the peptide 
    
    Example
    -------
    >>> seq = 'AAAEQAISVR'
    >>> frags = {
                    'b3_1': [214.1186178209, 0.48869178],
                    'b4_1': [343.16121090887, 0.29596102],
                    'b5_1': [471.21978841415, 0.13230422],
                    'b6_1': [542.25690219886, 0.1957216],
                    'y3_1': [361.21939449133, 0.51684165],
                    'y4_1': [474.30345846846, 0.22480424],
                    'y5_1': [545.34057225317, 0.35331511],
                    'y6_1': [673.39914975845, 0.5639957],
                    'y7_1': [802.44174284642, 1.0],
                    'y8_1': [873.47885663113, 0.8503218],
                    'y9_1': [944.51597041584, 0.49269193]
                }
    >>> convert_frags(seq, frags, constants.diann_mods, "rev")
    {
    'b3_1': [300.19178276116, 0.48869178],
    'b4_1': [371.22889654587004, 0.29596102],
    'b5_1': [499.28747405115, 0.13230422],
    'b6_1': [628.3300671391199, 0.1957216],
    'y3_1': [317.19317974349, 0.51684165],
    'y4_1': [388.2302935282, 0.22480424],
    'y5_1': [517.2728866161699, 0.35331511],
    'y6_1': [645.3314641214499, 0.5639957],
    'y7_1': [716.3685779061599, 1.0],
    'y8_1': [829.4526418832899, 0.8503218],
    'y9_1': [916.4846702875599, 0.49269193]
    }
    """

    new_seq = change_seq(seq=seq,rules=rules,tag=tag)

    split_seq = parse_peptide(new_seq)

    if tag:
       tags = [[t.strip("()") for t in re.findall(rf"(\({tag.name}.*?\))",i)] for i in split_seq]
       split_seq = [re.sub(rf"(\({tag.name}.*?\))","",i) for i in split_seq]

    else:
        tags = [[] for i in seq]
        
    close_d = {"[":"]","(":")"}
    mods = [[m.strip(m[0]+close_d[m[0]]) for m in extract_mod(i)] for i in split_seq]
    mod_masses = [sum([mod_table[j]  for j in i if j in mod_table]) for i in mods]
    ## assume AA is the first 
    unmod_seq = [i[0] for i in split_seq]
    
    if tag:
        tag_masses = [sum([tag.mass_dict[j]  for j in i if j in tag.mass_dict]) for i in tags]
    else:
        tag_masses = [0 for i in mods]
        
    new_frags = {}
    
    for frag in frags:
        
        ion,charge = frag.split("_")
        ion_type = ion[0]
        ion_nmr_loss = ion[1:]
        ion_nmr_loss_split = ion_nmr_loss.split("-")
        ion_nmr = int(ion_nmr_loss_split[0])
        loss = 0
        if len(ion_nmr_loss_split)>1:
            ion_loss = ion_nmr_loss_split[1]
            try:
                loss = mass.calculate_mass(ion_loss)
            except:
                loss=0
        if ion_type=="b":
            mz = mass.fast_mass(unmod_seq[:ion_nmr],ion_type,int(charge)) - (loss/float(charge)) + ((sum(tag_masses[:ion_nmr]) +sum(mod_masses[:ion_nmr]))/float(charge))
        
        if ion_type=="y":
            mz = mass.fast_mass(unmod_seq[-ion_nmr:],ion_type,int(charge)) - (loss/float(charge)) + ((sum(tag_masses[-ion_nmr:]) +sum(mod_masses[-ion_nmr:]))/float(charge))  

        new_frags[frag] = [mz, frags[frag][1]]

    #import pprint
    #print("new_frags:")
    #pprint.pprint(new_frags)
    #print("Type:", type(new_frags))
    #print("Structure Example:", list(new_frags.items())[:1])  # show one entry if possible
    #print()
    # Force error after debugging output
    #raise RuntimeError("Intentional debug stop after printing input information.")

    return new_frags



