from jackdaw.env import FactoredAction
from jackdaw.env.action_space import ActionType

#Set of allowed Jokers
ALLOWED_JOKERS = frozenset("""
    j_abstract j_cavendish j_stuntman j_raised_fist
    j_banner j_blue_joker j_misprint j_swashbuckler
    j_mystic_summit j_fibonacci j_green_joker j_gros_michel
    j_trousers j_sly j_ceremonial j_ice_cream
    j_supernova j_jolly j_space j_onyx_agate
    j_arrowhead j_duo j_stone j_odd_todd
    j_bull j_popcorn j_hanging_chad j_bootstraps
    j_splash j_smiley j_half j_joker j_mad
    j_castle j_shoot_the_moon j_ramen j_seeing_double
    j_scary_face j_scholar j_acrobat j_clever
    j_burglar j_baseball j_even_steven j_selzer j_wee
    j_greedy_joker j_gluttenous_joker j_wrathful_joker j_lusty_joker
""".split())


MIN_REROLL_CASH = 10

def choose_action(game, mask):
    if mask.type_mask[ActionType.SkipPack]:
        return choose_pack(game, mask)
    else:
        return choose_shop(game, mask)

def choose_pack(game, mask):
    #check which picks are legal
    legal_Jokers = mask.entity_masks.get(ActionType.PickPackCard, ())
    #pick the first Joker that is in our allowed list
    for index, (card, legal) in enumerate(zip(game.pack_cards, legal_Jokers)):
        if legal and card.key in ALLOWED_JOKERS:
            return FactoredAction(action_type=ActionType.PickPackCard, entity_target=index)
    #if no Joker is allowed, skip the pack
    return FactoredAction(action_type=ActionType.SkipPack)

def choose_shop(game, mask):

    dollars = game.dollars

    #check which picks are legal 
    legal_buys = mask.entity_masks.get(ActionType.BuyCard, ())
    #buy each Joker if it is in the allowed list
    for index, (card, legal) in enumerate(zip(game.shop_jokers, legal_buys)):
        if legal and card.key in ALLOWED_JOKERS:
            return FactoredAction(action_type=ActionType.BuyCard, entity_target=index)

    #check which packs are legal
    legal_packs = mask.entity_masks.get(ActionType.OpenBooster, ())
    #buy the pack if it is a buffoon pack
    for index, (card, legal) in enumerate(zip(game.shop_boosters, legal_packs)):
        if legal and "buffoon" in card.key and len(game.jokers) < 5:
            return FactoredAction(action_type=ActionType.OpenBooster, entity_target=index)

    #reroll the shop if we have enough money
    if mask.type_mask[ActionType.Reroll] and dollars >= MIN_REROLL_CASH:
        return FactoredAction(action_type=ActionType.Reroll)

    #otherwise exit
    return FactoredAction(action_type=ActionType.NextRound)
