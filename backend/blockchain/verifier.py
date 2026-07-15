from web3 import Web3

class BlockchainVerifier:

    def __init__(self):

        self.w3 = Web3(
            Web3.HTTPProvider(
                "http://127.0.0.1:7545"
            )
        )

    def get_hash_from_chain(
        self,
        contract,
        file_id
    ):

        return contract.functions.getHash(
            file_id
        ).call()

    def verify(
        self,
        current_hash,
        blockchain_hash
    ):

        return (
            current_hash ==
            blockchain_hash
        )